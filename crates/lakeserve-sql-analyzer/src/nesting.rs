//! How deeply the parsers recurse over the tokens of an input, counted before they do so: their
//! combinators neither stop nor move to a new stack at some depth, and a stack that overflows ends
//! the process.

use lakeserve_common::stack::{Room, check_chain, check_depth};
use lakeserve_sql_parser::token::{Keyword, Punctuation, Token};

use crate::error::SqlResult;

/// The most bytes of stack that the parsers take for each level that brackets nest.
const BYTES_PER_BRACKET: usize = 64 * 1024;
/// The most bytes that they take for each operator that may nest the rest of its expression.
const BYTES_PER_OPERATOR: usize = 32 * 1024;
/// The most bytes that copying and dropping the tree of a chain takes for each of its terms: what
/// parses and builds it goes over them in a loop.
const BYTES_PER_TERM: usize = 8 * 1024;
/// How many operators an expression without brackets and commas may have for each level that
/// statements may nest.
const OPERATORS_PER_LEVEL: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bracket {
    /// The statement itself.
    Root,
    Parenthesis,
    Square,
    /// That of a type, as in `ARRAY<INT>`.
    Angle,
    /// From `CASE` to `END`.
    Case,
}

/// A bracket that is open, and what of the expression in it may nest what follows.
#[derive(Debug, Clone, Copy)]
struct Open {
    bracket: Bracket,
    /// The operators since the last `AND` or `OR`, which binds less than those before it.
    operators: usize,
    /// The words since the last comma or clause that take all that follows, `AND` included.
    greedy: usize,
    /// The terms joined by `AND` or `OR` since the last comma or clause.
    terms: usize,
    /// Those of `BETWEEN` whose `AND` is still to come, which joins no terms.
    betweens: usize,
    /// The queries joined by set operations.
    queries: usize,
}

impl Open {
    fn new(bracket: Bracket) -> Self {
        Self {
            bracket,
            operators: 0,
            greedy: 0,
            terms: 0,
            betweens: 0,
            queries: 0,
        }
    }

    /// An expression ends here, with all that it nests.
    fn end_expression(&mut self) {
        (self.operators, self.greedy) = (0, 0);
        (self.terms, self.betweens) = (0, 0);
    }

    fn nesting(&self) -> usize {
        self.operators + self.greedy
    }
}

/// What the parsers will recurse over, up to the token that was read last.
struct Nesting {
    open: Vec<Open>,
    /// The operators that may nest what follows in all brackets but the last.
    outer: usize,
    /// Whether the last token may be the end of an expression: a word after it that is a keyword
    /// goes on with the statement, where one after an operator is the name of a column.
    after_value: bool,
    /// The most of each so far.
    brackets: usize,
    operators: usize,
    chain: usize,
}

impl Nesting {
    fn new() -> Self {
        Self {
            open: vec![Open::new(Bracket::Root)],
            outer: 0,
            after_value: false,
            brackets: 0,
            operators: 0,
            chain: 0,
        }
    }

    fn open(&mut self, bracket: Bracket) {
        self.outer += self.open.last().map_or(0, Open::nesting);
        self.open.push(Open::new(bracket));
        self.brackets = self.brackets.max(self.open.len() - 1);
        self.after_value = false;
    }

    /// Closes the last `bracket`, if one is open below only brackets that `through` says were
    /// none, as the `<` of `map < 1`.
    fn close(&mut self, bracket: Bracket, through: impl Fn(Bracket) -> bool) -> bool {
        let at = self
            .open
            .iter()
            .rposition(|open| open.bracket == bracket || !through(open.bracket));
        match at {
            Some(at) if at > 0 && self.open[at].bracket == bracket => {
                self.open.truncate(at);
                self.outer = self.open[..at - 1].iter().map(Open::nesting).sum();
                self.after_value = true;
                true
            }
            _ => false,
        }
    }

    fn current(&mut self, f: impl FnOnce(&mut Open)) {
        if let Some(open) = self.open.last_mut() {
            f(open);
            self.operators = self.operators.max(self.outer + open.nesting());
            self.chain = self.chain.max(open.terms).max(open.queries);
        }
    }

    fn operator(&mut self) {
        self.current(|open| open.operators += 1);
        self.after_value = false;
    }

    fn punctuation(&mut self, punctuation: Punctuation, previous: Option<&Token>) {
        use Punctuation as P;

        let after = |p| matches!(previous, Some(Token::Punctuation(x)) if *x == p);
        let after_type = matches!(
            previous,
            Some(Token::Word {
                keyword: Some(Keyword::Array | Keyword::Map | Keyword::Struct),
                ..
            })
        );
        match punctuation {
            P::LeftParenthesis => self.open(Bracket::Parenthesis),
            P::LeftBracket => {
                // A subscript nests what it is of.
                if self.after_value {
                    self.current(|open| open.operators += 1);
                }
                self.open(Bracket::Square);
            }
            P::LessThan if after_type => self.open(Bracket::Angle),
            P::RightParenthesis => {
                self.close(Bracket::Parenthesis, |_| true);
            }
            P::RightBracket => {
                self.close(Bracket::Square, |_| true);
            }
            // The body of a lambda function.
            P::GreaterThan if after(P::Minus) => {
                self.current(|open| open.greedy += 1);
                self.after_value = false;
            }
            P::GreaterThan if self.close(Bracket::Angle, |_| false) => {}
            P::Comma | P::Semicolon => {
                self.current(|open| {
                    open.end_expression();
                    if punctuation == P::Semicolon {
                        open.queries = 0;
                    }
                });
                self.after_value = false;
            }
            P::QuestionMark => self.after_value = true,
            _ => self.operator(),
        }
    }

    fn keyword(&mut self, keyword: Keyword, previous: Option<&Token>) {
        use Keyword as K;

        match keyword {
            K::Case => self.open(Bracket::Case),
            K::Not
            | K::Like
            | K::Ilike
            | K::Rlike
            | K::Regexp
            | K::Similar
            | K::To
            | K::Div
            | K::Is
            | K::In
            | K::Distinct
            | K::Escape
            | K::Collate
            | K::All
            | K::Any
            | K::Some
            | K::As => self.operator(),
            K::Interval | K::Explain => {
                self.current(|open| open.greedy += 1);
                self.after_value = false;
            }
            K::Between
                if self.after_value
                    || matches!(
                        previous,
                        Some(Token::Word {
                            keyword: Some(K::Not),
                            ..
                        })
                    ) =>
            {
                self.current(|open| open.betweens += 1);
                self.operator();
            }
            // The name of a column, as they are not reserved.
            _ if !self.after_value => {
                self.after_value = !matches!(
                    keyword,
                    K::And | K::Or | K::From | K::When | K::Then | K::Else
                );
            }
            K::And if self.open.last().is_some_and(|open| open.betweens > 0) => {
                self.current(|open| open.betweens -= 1);
                self.operator();
            }
            K::And | K::Or => {
                self.current(|open| {
                    (open.operators, open.betweens) = (0, 0);
                    open.terms += 1;
                });
                self.after_value = false;
            }
            K::End if self.close(Bracket::Case, |bracket| bracket == Bracket::Angle) => {}
            K::Union | K::Except | K::Intersect | K::Minus => {
                self.current(|open| {
                    open.end_expression();
                    open.queries += 1;
                });
                self.after_value = false;
            }
            K::Select
            | K::From
            | K::Where
            | K::Group
            | K::Having
            | K::Order
            | K::Join
            | K::On
            | K::When
            | K::Then
            | K::Else => {
                self.current(Open::end_expression);
                self.after_value = false;
            }
            _ => {}
        }
    }

    fn token(&mut self, token: &Token, previous: Option<&Token>) {
        match token {
            Token::Punctuation(punctuation) => self.punctuation(*punctuation, previous),
            // The name of a field.
            Token::Word { .. }
                if matches!(previous, Some(Token::Punctuation(Punctuation::Period))) =>
            {
                self.after_value = true;
            }
            Token::Word {
                keyword: Some(keyword),
                ..
            } => self.keyword(*keyword, previous),
            _ => self.after_value = true,
        }
    }
}

/// The room on the stack that the parsers need for `tokens`; fails if they nest too deeply.
pub(crate) fn room_to_parse<'a, 't: 'a>(
    tokens: impl IntoIterator<Item = &'a Token<'t>>,
) -> SqlResult<Room> {
    let mut nesting = Nesting::new();
    let mut previous = None;
    for token in tokens.into_iter().filter(|token| !token.is_whitespace()) {
        nesting.token(token, previous);
        check_depth(nesting.brackets)?;
        check_depth(nesting.operators.div_ceil(OPERATORS_PER_LEVEL))?;
        check_chain(nesting.chain + 1)?;
        previous = Some(token);
    }
    let Nesting {
        brackets,
        operators,
        chain,
        ..
    } = nesting;
    let bytes =
        brackets * BYTES_PER_BRACKET + operators * BYTES_PER_OPERATOR + chain * BYTES_PER_TERM;
    let levels = brackets + operators + chain / 8;
    Ok(Room::new(levels, bytes.div_ceil(levels.max(1)))?)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use lakeserve_common::spec;
    use lakeserve_common::stack::{grow, max_chain, max_depth};
    use lakeserve_sql_parser::ast::statement::Statement;

    use crate::error::SqlResult;
    use crate::parser::{parse_data_type, parse_expression, parse_one_statement};
    use crate::statement::from_ast_statement;

    fn plan(sql: &str) -> SqlResult<spec::Plan> {
        from_ast_statement(parse_one_statement(sql)?)
    }

    /// Runs `f` on a thread with 1 MiB of stack, less than any that the server starts: an overflow
    /// ends the process that runs the tests.
    fn on_thread<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .name("on_thread".to_string())
            .stack_size(1 << 20)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap()
    }

    fn nest(times: usize, inner: &str, before: &str, after: &str) -> String {
        [&before.repeat(times), inner, &after.repeat(times)].concat()
    }

    /// Statements that nest `n` levels deep in every way that the grammar has.
    fn deep(n: usize) -> Vec<(&'static str, String)> {
        let select = |expr: String| format!("SELECT {expr}");
        vec![
            ("parentheses", select(nest(n, "1", "(", ")"))),
            ("functions", select(nest(n, "a", "abs(", ")"))),
            ("subscripts", select(nest(n, "a", "a[", "]"))),
            ("not", select(nest(n, "a", "NOT ", ""))),
            ("not before a name that is a clause", {
                select(nest(n, "a", "NOT values = ", ""))
            }),
            ("minus", select(nest(n, "a", "- ", ""))),
            ("minus of a product", select(nest(n, "a", "- and * ", ""))),
            ("case", {
                select(nest(n, "a", "CASE WHEN a THEN 1 ELSE ", " END"))
            }),
            ("case of a column named end", {
                select(nest(n, "a", "CASE WHEN end THEN ", " END"))
            }),
            ("casts", select(nest(n, "a", "", "::int"))),
            ("elements", select(nest(n, "a", "", "[0]"))),
            ("fields", select(nest(n, "a", "", ".a"))),
            ("tests", select(nest(n, "a", "", " IS NULL"))),
            ("sum", select(nest(n, "a", "", " + a"))),
            (
                "lambdas",
                select(format!("f({})", nest(n, "a", "x -> ", ""))),
            ),
            ("lambdas joined", {
                select(format!("f({})", nest(n, "a", "x -> a AND ", "")))
            }),
            ("types", {
                select(format!("CAST(a AS {})", nest(n, "int", "array<", ">")))
            }),
            ("struct types", {
                select(format!("CAST(a AS {})", nest(n, "int", "struct<a: ", ">")))
            }),
            ("subqueries", {
                nest(n, "SELECT 1", "SELECT * FROM (", ") t")
            }),
            ("scalar subqueries", {
                nest(n, "SELECT 1", "SELECT (", ")")
            }),
            ("exists", {
                nest(n, "SELECT 1", "SELECT 1 WHERE EXISTS (", ")")
            }),
            ("nested queries", nest(n, "SELECT 1", "(", ")")),
            ("nested tables", {
                format!("SELECT * FROM {}", nest(n, "t", "(", ")"))
            }),
            ("joins", format!("SELECT * FROM t{}", " JOIN t".repeat(n))),
            ("tables", format!("SELECT * FROM t{}", ", t".repeat(n))),
            ("lateral views", {
                format!("SELECT * FROM t{}", " LATERAL VIEW f(a) v AS b".repeat(n))
            }),
            ("intersect", {
                format!("SELECT 1{}", " INTERSECT SELECT 1".repeat(n))
            }),
            ("common table expressions", {
                nest(n, "SELECT 1", "WITH c AS (", ") SELECT * FROM c")
            }),
            ("explain", nest(n, "SELECT 1", "EXPLAIN ", "")),
            ("comments", format!("SELECT 1 {}", nest(n, "", "/*", "*/"))),
        ]
    }

    #[test]
    fn statements_that_nest_deeply_have_a_plan() {
        on_thread(|| {
            for (name, sql) in deep(200) {
                let plan = plan(&sql);
                assert!(plan.is_ok(), "{name}: {}", plan.unwrap_err());
                // The spare bytes suffice to copy, show and drop it.
                let plan = plan.unwrap();
                grow(|| {
                    assert_eq!(plan.clone(), plan, "{name}");
                    assert!(!format!("{plan:?}").is_empty());
                    drop(plan);
                });
            }
        });
    }

    #[test]
    fn statements_that_nest_too_deeply_are_refused() {
        on_thread(|| {
            for (name, sql) in deep(10 * max_depth()) {
                let plan = plan(&sql);
                if ["comments", "fields"].contains(&name) {
                    continue;
                }
                let error = plan.unwrap_err().to_string();
                let refused = ["nests more than", "chains more than"];
                assert!(refused.iter().any(|r| error.contains(r)), "{name}: {error}");
            }
        });
    }

    #[test]
    fn statements_that_do_not_end_or_do_not_begin_are_refused() {
        on_thread(|| {
            let n = 5 * max_depth();
            for text in [
                "(",
                "[",
                "CASE WHEN ",
                "ARRAY<",
                "NOT a BETWEEN 1 AND ",
                "a BETWEEN 1 AND b LIKE ",
                "SELECT (",
                ")",
            ] {
                let expression = text.repeat(n);
                let sql = format!("SELECT {expression}");
                assert!(parse_one_statement(&sql).is_err(), "{text}");
                assert!(parse_expression(&expression).is_err(), "{text}");
            }
            assert!(parse_data_type(&"map<int,".repeat(n)).is_err());
        });
    }

    /// Chains of `n` terms in every way that the grammar has.
    fn chains(n: usize) -> Vec<(&'static str, String)> {
        let term = |i: usize| match i % 7 {
            0 => format!("a = {i}"),
            1 => format!("NOT a > {i}"),
            2 => format!("a BETWEEN {i} AND {i} + 1"),
            3 => format!("NOT a NOT BETWEEN -{i} AND 1"),
            4 => "a IS NOT NULL".to_string(),
            5 => format!("a IN (1, {i})"),
            _ => format!("(a LIKE '{i}' OR b AND NOT a)"),
        };
        let join = |operator: &str, term: &dyn Fn(usize) -> String| {
            let terms = (0..n).map(term).collect::<Vec<_>>().join(operator);
            format!("SELECT * FROM t WHERE {terms}")
        };
        let mut mixed = format!("SELECT * FROM t WHERE {}", term(0));
        for i in 1..n {
            mixed.push_str([" AND ", " OR ", " AND "][i % 3]);
            mixed.push_str(&term(i));
        }
        vec![
            ("or", join(" OR ", &|_| "a = 1".to_string())),
            ("and", join(" AND ", &|_| "a = 1".to_string())),
            ("or of all kinds", join(" OR ", &term)),
            ("and of all kinds", join(" AND ", &term)),
            (
                "and of betweens",
                join(" AND ", &|_| "a BETWEEN 1 AND 2".into()),
            ),
            ("and, or", mixed),
            ("union all", vec!["SELECT 1"; n].join(" UNION ALL ")),
        ]
    }

    #[test]
    fn chains_are_not_nested_and_are_refused_when_too_long() {
        on_thread(|| {
            for n in [2, 33, 1000] {
                for (name, sql) in chains(n) {
                    let plan = plan(&sql);
                    assert!(plan.is_ok(), "{name} {n}: {}", plan.unwrap_err());
                    let plan = plan.unwrap();
                    assert_eq!(plan.clone(), plan, "{name} {n}");
                }
            }
            for (name, sql) in chains(max_chain() + 1) {
                let error = plan(&sql).unwrap_err().to_string();
                assert!(error.contains("chains more than"), "{name}: {error}");
            }
        });
    }

    #[test]
    fn wide_statements_are_not_deep() {
        let list = |term: &str, n: usize| vec![term; n].join(", ");
        for sql in [
            format!("SELECT * FROM t WHERE a IN ({})", list("-1.5", 10_000)),
            format!("VALUES {}", list("(1, -2, 'a')", 2000)),
            format!("SELECT {}", list("NOT a = -b.c::int[1] AND map < 3", 200)),
            format!(
                "SELECT CASE {} END",
                "WHEN NOT a = -1 THEN - 2 ".repeat(2000)
            ),
            format!("SELECT {}", list("CASE WHEN a.end > 1 THEN a END", 1000)),
            format!(
                "SELECT * FROM t WHERE a IN ({})",
                list("'/* /* /*'", 10_000)
            ),
        ] {
            assert!(parse_one_statement(&sql).is_ok(), "{}", &sql[..60]);
        }
    }

    /// What the grammar nests is counted at least, however the words are put together: too low a
    /// count overflows the stack of this test. Without words that open brackets: the parser takes
    /// long to give up on many that do not end.
    #[test]
    fn random_statements_do_not_overflow() {
        const WORDS: [&str; 30] = [
            "[",
            "CASE",
            "WHEN",
            "THEN",
            "ELSE",
            "END",
            "NOT",
            "-",
            "~",
            "a",
            "end",
            "on",
            "values",
            "AND",
            "OR",
            "=",
            "<",
            ">",
            "BETWEEN",
            "LIKE",
            "INTERVAL",
            "array<",
            "::",
            ".",
            ",",
            ")",
            "]",
            "SELECT",
            "FROM",
            "UNION ALL",
        ];
        on_thread(|| {
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut random = |n: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                usize::try_from(state % n as u64).unwrap()
            };
            for _ in 0..60 {
                // A few words, repeated, as nesting is of one kind mostly.
                let length = 1 + random(7);
                let unit = (0..length)
                    .map(|_| WORDS[random(WORDS.len())])
                    .collect::<Vec<_>>()
                    .join(" ");
                let sql = format!("SELECT {}", format!("{unit} ").repeat(300));
                let _: SqlResult<Statement> = parse_one_statement(&sql);
            }
        });
    }
}
