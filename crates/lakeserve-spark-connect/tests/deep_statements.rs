//! Statements that nest deeply or chain many terms, sent as clients send them: the server runs
//! them or fails them, and goes on serving.
#![expect(clippy::unwrap_used)]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use lakeserve_common::config::AppConfig;
use lakeserve_common::runtime::RuntimeHandle;
use lakeserve_common::stack::max_chain;
use lakeserve_common_datafusion::session::job::JobRunner;
use lakeserve_execution::job_runner::LocalJobRunner;
use lakeserve_execution::memory_pool::MemoryJoinSetTracer;
use lakeserve_session::error::SessionResult;
use lakeserve_session::session_factory::SessionJobRunnerFactory;
use lakeserve_spark_connect::entrypoint::{ServerServices, serve};
use lakeserve_spark_connect::http::{AllowedHosts, HttpEndpoint};
use lakeserve_spark_connect::spark::connect::execute_plan_response::ResponseType;
use lakeserve_spark_connect::spark::connect::expression::{
    ExprType, Literal, UnresolvedAttribute, UnresolvedFunction, literal,
};
use lakeserve_spark_connect::spark::connect::relation::RelType;
use lakeserve_spark_connect::spark::connect::{
    ExecutePlanRequest, ExecutePlanResponse, Expression, Range, Relation,
};
use lakeserve_telemetry::DefaultJoinSetTracer;
use lakeserve_telemetry::telemetry::init_telemetry_with_tracer;
use prost::Message;
use prost::bytes::BufMut;
use prost::encoding::{WireType, encode_key, encode_varint};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::runtime::{Builder, Handle};
use tonic::client::Grpc;
use tonic::codec::{Codec, EncodeBuf, Encoder};
use tonic::codegen::http::uri::PathAndQuery;
use tonic::transport::Channel;
use tonic::{Request, Status};
use tonic_prost::ProstCodec;

/// The longest an answer may take, in a build without optimizations.
const TIMEOUT: Duration = Duration::from_secs(240);

/// Has the tasks of a query run as its work, as the server does.
static TRACER: MemoryJoinSetTracer = MemoryJoinSetTracer::new(&DefaultJoinSetTracer);

struct LocalJobs;

impl SessionJobRunnerFactory for LocalJobs {
    fn create(&self, session_id: String) -> SessionResult<Box<dyn JobRunner>> {
        Ok(Box::new(LocalJobRunner::new(session_id)))
    }
}

/// The body of the response to `sql`.
async fn post(address: SocketAddr, sql: &str) -> String {
    let body = format!(r#"{{"sql": "{sql}"}}"#);
    let request = format!(
        "POST /v1/query HTTP/1.1\r\nhost: {address}\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    );
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    tokio::time::timeout(TIMEOUT, stream.read_to_string(&mut response))
        .await
        .unwrap()
        .unwrap();
    response.split_once("\r\n\r\n").unwrap().1.to_string()
}

fn expression(expr_type: ExprType) -> Expression {
    Expression {
        expr_type: Some(expr_type),
        ..Default::default()
    }
}

/// The comparison of `id` with `value`.
fn compare(operator: &str, value: i64) -> Vec<u8> {
    let id = expression(ExprType::UnresolvedAttribute(UnresolvedAttribute {
        unparsed_identifier: "id".to_string(),
        ..Default::default()
    }));
    let value = expression(ExprType::Literal(Literal {
        literal_type: Some(literal::LiteralType::Long(value)),
        ..Default::default()
    }));
    expression(ExprType::UnresolvedFunction(UnresolvedFunction {
        function_name: operator.to_string(),
        arguments: vec![id, value],
        ..Default::default()
    }))
    .encode_to_vec()
}

/// The start of the field `number` that holds `size` bytes.
fn start(number: u32, size: usize) -> Vec<u8> {
    let mut start = vec![];
    encode_key(number, WireType::LengthDelimited, &mut start);
    encode_varint(size as u64, &mut start);
    start
}

fn field(number: u32, value: &[u8]) -> Vec<u8> {
    [&start(number, value.len()), value].concat()
}

/// `innermost` within `n` messages, of which `around` gives the bytes before and after a field of
/// some size. `prost` would take minutes to encode as deep a message, as it measures each level
/// with all that is in it, and the connection waits meanwhile until the server gives it up.
fn nest(innermost: Vec<u8>, n: i64, around: impl Fn(usize, i64) -> (Vec<u8>, Vec<u8>)) -> Vec<u8> {
    let (mut before, mut after, mut size) = (vec![], vec![], innermost.len());
    for i in 0..n {
        let (start, end) = around(size, i);
        size += start.len() + end.len();
        before.push(start);
        after.push(end);
    }
    before.reverse();
    [before.concat(), innermost, after.concat()].concat()
}

/// The `Relation` that filters a relation of `size` bytes: what is before and after that.
fn filter(size: usize, condition: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (input, condition) = (start(1, size), field(2, condition));
    let filter = start(4, input.len() + size + condition.len());
    ([filter, input].concat(), condition)
}

/// The `Expression` that calls the function `name` with an argument of `size` bytes and those
/// after it.
fn call(name: &str, size: usize, others: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let before = [field(1, name.as_bytes()), start(2, size)].concat();
    let function = start(3, before.len() + size + others.len());
    ([function, before].concat(), others.to_vec())
}

/// The numbers 0 to 9.
fn numbers() -> Vec<u8> {
    let range = Range {
        start: Some(0),
        end: 10,
        step: 1,
        num_partitions: None,
    };
    Relation {
        rel_type: Some(RelType::Range(range)),
        ..Default::default()
    }
    .encode_to_vec()
}

fn numbers_where(condition: &[u8]) -> Vec<u8> {
    nest(numbers(), 1, |size, _| filter(size, condition))
}

/// `df.filter(..).filter(..)...`, each of which drops a number of the first five.
fn filters(n: i64) -> Vec<u8> {
    nest(numbers(), n, |size, i| filter(size, &compare("!=", i % 5)))
}

/// The terms joined by `operator` two by two, from the left as clients do.
fn chain(operator: &str, comparison: &str, n: i64) -> Vec<u8> {
    let chain = nest(compare(comparison, 0), n - 1, |size, i| {
        call(operator, size, &field(2, &compare(comparison, i + 1)))
    });
    numbers_where(&chain)
}

/// The numbers for which `abs(abs(...))` is not less than 0.
fn nested_calls(n: i64) -> Vec<u8> {
    let calls = nest(compare("-", 5), n, |size, _| call("abs", size, &[]));
    let zero = expression(ExprType::Literal(Literal {
        literal_type: Some(literal::LiteralType::Long(0)),
        ..Default::default()
    }));
    let (before, after) = call(">=", calls.len(), &field(2, &zero.encode_to_vec()));
    numbers_where(&[before, calls, after].concat())
}

/// Sends messages that are encoded already.
struct Encoded;

impl Codec for Encoded {
    type Encode = Vec<u8>;
    type Decode = ExecutePlanResponse;
    type Encoder = Self;
    type Decoder = <ProstCodec<(), ExecutePlanResponse> as Codec>::Decoder;

    fn encoder(&mut self) -> Self {
        Self
    }

    fn decoder(&mut self) -> Self::Decoder {
        ProstCodec::<(), ExecutePlanResponse>::default().decoder()
    }
}

impl Encoder for Encoded {
    type Item = Vec<u8>;
    type Error = Status;

    fn encode(&mut self, item: Vec<u8>, buffer: &mut EncodeBuf<'_>) -> Result<(), Status> {
        buffer.put_slice(&item);
        Ok(())
    }
}

/// The number of rows of `relation`, or the message of its error.
async fn count(channel: &Channel, relation: Vec<u8>) -> Result<i64, String> {
    let request = ExecutePlanRequest {
        session_id: uuid::Uuid::new_v4().to_string(),
        ..Default::default()
    };
    let request = [request.encode_to_vec(), field(3, &field(1, &relation))].concat();
    let path = PathAndQuery::from_static("/spark.connect.SparkConnectService/ExecutePlan");
    let mut client = Grpc::new(channel.clone()).max_encoding_message_size(usize::MAX);
    let rows = async {
        client.ready().await.unwrap();
        let response = client
            .server_streaming(Request::new(request), path, Encoded)
            .await?;
        let mut stream = response.into_inner();
        let mut rows = 0;
        while let Some(response) = stream.message().await? {
            if let Some(ResponseType::ArrowBatch(batch)) = response.response_type {
                rows += batch.row_count;
            }
        }
        Ok::<_, Status>(rows)
    };
    tokio::time::timeout(TIMEOUT, rows)
        .await
        .unwrap()
        .map_err(|status| status.message().to_string())
}

async fn sql_statements(address: SocketAddr) {
    let terms = |n: usize| {
        (0..n)
            .map(|i| format!("id = {i}"))
            .collect::<Vec<_>>()
            .join(" OR ")
    };
    let differences = |n: usize| {
        (1..=n)
            .map(|i| format!("id <> {i}"))
            .collect::<Vec<_>>()
            .join(" AND ")
    };
    let nested = |n: usize| {
        format!(
            "{}SELECT 1 AS a{}",
            "SELECT a FROM (".repeat(n),
            ") t".repeat(n)
        )
    };
    for (sql, expected) in [
        (
            format!("SELECT id FROM range(3) WHERE {}", terms(2000)),
            r#""rows":[["0"],["1"],["2"]]"#,
        ),
        (
            format!("SELECT id FROM range(3) WHERE {}", differences(2000)),
            r#""rows":[["0"]]"#,
        ),
        (differences(max_chain() + 1), "chains more than"),
        (terms(60_000), "chains more than"),
        (
            format!(
                "SELECT count(*) FROM ({})",
                vec!["SELECT 1"; 500].join(" UNION ALL ")
            ),
            r#""rows":[["500"]]"#,
        ),
        (vec!["SELECT 1"; 50_000].join(" UNION ALL "), "more than"),
        (nested(200), r#""rows":[["1"]]"#),
        (nested(20_000), "nests more than"),
        (
            format!("SELECT {}1{}", "(".repeat(200_000), ")".repeat(200_000)),
            "nests more than",
        ),
        (format!("SELECT {}", "(".repeat(200_000)), "nests more than"),
        // Texts that nest, for functions that parse them.
        (
            format!(
                "SELECT schema_of_json('{}{}')",
                "[".repeat(200_000),
                "]".repeat(200_000)
            ),
            "nests more than",
        ),
        (
            "SELECT date_format(current_date(), repeat('[', 200000)) AS formatted_with_a_pattern"
                .to_string(),
            "nests more than",
        ),
        (
            format!(
                "SELECT from_json('[]', '{}INT{}')",
                "ARRAY<".repeat(50_000),
                ">".repeat(50_000)
            ),
            "nests more than",
        ),
    ] {
        let sql = if sql.starts_with("id") {
            format!("SELECT id FROM range(3) WHERE {sql}")
        } else {
            sql
        };
        // The last one shown is the one that ended the process.
        eprintln!("{} bytes: {}", sql.len(), &sql[..80]);
        let body = post(address, &sql).await;
        assert!(
            body.contains(expected),
            "{}: {}",
            &sql[..80],
            &body[..body.len().min(400)]
        );
    }
}

async fn relations(channel: &Channel) {
    for (name, relation, rows) in [
        ("640 filters", filters(640), Some(5)),
        ("2,000 terms of or", chain("or", "==", 2000), Some(10)),
        ("2,000 terms of and", chain("and", "!=", 2000), Some(0)),
        ("300 calls", nested_calls(300), Some(10)),
        ("5,000 filters", filters(5000), None),
        ("10,000 terms", chain("or", "==", 10_000), None),
        ("5,000 calls", nested_calls(5000), None),
    ] {
        eprintln!("{name}");
        // Another query on the same connection goes on.
        let (result, others) = tokio::join!(count(channel, relation), count(channel, numbers()));
        assert_eq!(others, Ok(10), "{name}");
        match (result, rows) {
            (Err(error), None) => assert!(error.contains("more than"), "{name}: {error}"),
            (result, rows) => assert_eq!(result.ok(), rows, "{name}"),
        }
    }
}

/// Sends the statements to a server whose threads have stacks of `stack_size` bytes.
fn serve_on(stack_size: usize, config: &Arc<AppConfig>) {
    let clients = Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let server = Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(stack_size)
        .enable_all()
        .build()
        .unwrap();
    server.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let connect =
            Channel::from_shared(format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let address = http.local_addr().unwrap();
        let requests = clients.spawn(async move {
            sql_statements(address).await;
            let channel = connect.connect().await.unwrap();
            relations(&channel).await;
            let body = post(address, "SELECT 42").await;
            assert!(body.contains(r#""rows":[["42"]]"#), "{body}");
        });
        let services = ServerServices {
            runtime: RuntimeHandle::new(Handle::current(), Handle::current()),
            resources: Default::default(),
            job_runners: Box::new(LocalJobs),
            admission: Arc::new(|_| Box::pin(async { Ok(Box::new(()) as Box<dyn Send + Sync>) })),
            queries: Arc::default(),
            password: None,
            inserts: None,
            maintenance: Default::default(),
        };
        let endpoint = HttpEndpoint {
            listener: http,
            allowed_hosts: AllowedHosts::default(),
            contrast_link: true,
        };
        let requests = async {
            requests.await.unwrap();
        };
        serve(
            listener,
            Some(endpoint),
            requests,
            Arc::clone(config),
            services,
        )
        .await
        .unwrap();
    });
    clients.shutdown_background();
}

#[test]
fn deep_statements_run_or_fail_and_the_server_goes_on() {
    let config = Arc::new(AppConfig::load(None).unwrap());
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            init_telemetry_with_tracer(&config.telemetry, &config.catalog.system, &TRACER)
        })
        .unwrap();
    // Less than the server's threads have by default, 8 MiB, and without what it configures: the
    // statements must not count on the threads they run on.
    for stack_size in [2 << 20, 1 << 20] {
        eprintln!("threads with {stack_size} bytes of stack");
        serve_on(stack_size, &config);
    }
}
