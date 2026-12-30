//! How deeply plans nest, counted without recursion, for the room on the stack that DataFusion
//! needs to plan and run them: see [`lakeserve_common::stack`].

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::BinaryExpr as PhysicalBinaryExpr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{DataFusionError, Result};
use datafusion_expr::expr::{BinaryExpr, Exists, InSubquery, SetComparison};
use datafusion_expr::{Distinct, Expr, LogicalPlan, Operator};
use lakeserve_common::error::CommonError;
use lakeserve_common::stack::{self, AskForRoom, Room, check_operators};

/// The most bytes of stack that analyzing, optimizing and planning take for a level.
const PLANNING_BYTES_PER_LEVEL: usize = 32 * 1024;
/// The most bytes that the operators and expressions of a level take as they run.
const RUNNING_BYTES_PER_LEVEL: usize = 16 * 1024;
/// The most bytes that the resolver takes for a level of a plan that it reads, such as to find its
/// references to an outer query.
const RESOLVING_BYTES_PER_LEVEL: usize = 8 * 1024;
/// What each level of a plan of very many has at least. Most of those are of expressions, that
/// take under 3 KiB each; how many operators there are among them is limited.
const LEAST_BYTES_PER_LEVEL: usize = 8 * 1024;

/// The room that planning `plan` needs; fails if it nests too deeply to be planned.
pub fn room_to_plan(plan: &LogicalPlan) -> Result<Room> {
    planning_room(depth_of(plan, &KnownDepths::default())?)
}

/// Has the resolver go on only with room to work on `plan`, which may be that of a view, on the
/// stack; fails if `plan` nests too deeply to be planned.
pub async fn make_room_to_resolve(plan: &LogicalPlan) -> Result<()> {
    let room = resolving_room(depth_of(plan, &KnownDepths::default())?)?;
    AskForRoom::new(room).await.map_err(refused)
}

fn resolving_room(depth: Depth) -> Result<Room> {
    planning_room(depth)?;
    Ok(Room::at_most(depth.levels(), RESOLVING_BYTES_PER_LEVEL))
}

fn planning_room(depth: Depth) -> Result<Room> {
    check_operators(depth.operators, depth.nodes).map_err(refused)?;
    Room::at_least(
        depth.levels(),
        PLANNING_BYTES_PER_LEVEL,
        LEAST_BYTES_PER_LEVEL,
    )
    .map_err(refused)
}

/// [`stack::deeper`] for what parses a text that nests, such as the pattern of a date.
pub fn deeper<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    stack::deeper(|| Ok(f())).map_err(refused)?
}

/// The error of what nests too deeply.
fn refused(error: CommonError) -> DataFusionError {
    match error {
        CommonError::InvalidArgument(message) => DataFusionError::Plan(message),
        error => DataFusionError::External(Box::new(error)),
    }
}

/// The room that running `plan` needs, and what walks over it before.
pub fn room_to_run(plan: &Arc<dyn ExecutionPlan>) -> Result<Room> {
    Room::at_least(
        physical_levels(plan)?,
        RUNNING_BYTES_PER_LEVEL,
        LEAST_BYTES_PER_LEVEL,
    )
    .map_err(refused)
}

/// `stream`, polled with `room`.
pub fn stream_in_room(room: Room, stream: SendableRecordBatchStream) -> SendableRecordBatchStream {
    let schema = stream.schema();
    Box::pin(RecordBatchStreamAdapter::new(schema, room.future(stream)))
}

/// How deeply a plan nests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Depth {
    /// The most operators on a path from its root, but for `DISTINCT`.
    operators: usize,
    /// The most operators on such a path, with any `DISTINCT`.
    nodes: usize,
    /// The most levels on such a path, counting what an optimizer may nest there: it merges the
    /// expressions of a node into those of the nodes below, and joins the terms of `AND` and
    /// `OR`, however they nest, one level deeper for each.
    levels: usize,
}

impl Depth {
    /// The levels to make room for: a `DISTINCT` takes little of what any other operator may.
    fn levels(self) -> usize {
        self.levels + self.nodes.div_ceil(4)
    }

    fn below(self, above: Self) -> Self {
        Self {
            operators: above.operators + self.operators,
            nodes: above.nodes + self.nodes,
            levels: above.levels + self.levels,
        }
    }

    fn max(self, other: Self) -> Self {
        Self {
            operators: self.operators.max(other.operators),
            nodes: self.nodes.max(other.nodes),
            levels: self.levels.max(other.levels),
        }
    }
}

/// The depths of plans that are read by the plans resolved after them, so that each is walked
/// once: a chain of `WITH` queries, each of which reads the one before, would otherwise be walked
/// from each of them.
#[derive(Default)]
pub struct KnownDepths(HashMap<usize, (Arc<LogicalPlan>, Depth)>);

impl KnownDepths {
    /// Adds `plan`, and returns the room for the resolver to work on it; fails if it nests too
    /// deeply to be planned.
    pub fn add(&mut self, plan: &Arc<LogicalPlan>) -> Result<Room> {
        let depth = depth_of(plan, self)?;
        let room = resolving_room(depth)?;
        // The plan is kept, so that no other takes its address.
        self.0
            .insert(Arc::as_ptr(plan).addr(), (Arc::clone(plan), depth));
        Ok(room)
    }

    fn get(&self, plan: &LogicalPlan) -> Option<Depth> {
        let (_, depth) = self.0.get(&std::ptr::from_ref(plan).addr())?;
        Some(*depth)
    }
}

/// The depth of `plan`, with that of the plans in `known`.
fn depth_of(plan: &LogicalPlan, known: &KnownDepths) -> Result<Depth> {
    let mut subqueries = vec![];
    let mut deepest = depth_with_inputs(plan, Depth::default(), known, &mut subqueries)?;
    while let Some((plan, above)) = subqueries.pop() {
        deepest = deepest.max(depth_with_inputs(&plan, above, known, &mut subqueries)?);
    }
    Ok(deepest)
}

/// [`depth_of`] `plan` below `above`, but for its subqueries: they are added to `subqueries`,
/// each with what is above it.
fn depth_with_inputs(
    plan: &LogicalPlan,
    above: Depth,
    known: &KnownDepths,
    subqueries: &mut Vec<(Arc<LogicalPlan>, Depth)>,
) -> Result<Depth> {
    let mut deepest = Depth::default();
    let mut seen = Seen::default();
    let mut nodes = vec![(plan, above)];
    while let Some((node, above)) = nodes.pop() {
        if let Some(depth) = known.get(node) {
            deepest = deepest.max(depth.below(above));
            continue;
        }
        let Some(above) = seen.deeper(std::ptr::from_ref(node).cast(), above) else {
            continue;
        };
        let mut expressions = 0;
        let mut inner = vec![];
        node.apply_expressions(|expr| {
            expressions = expressions.max(expression_levels(expr, &mut inner)?);
            Ok(TreeNodeRecursion::Continue)
        })?;
        let distinct = matches!(node, LogicalPlan::Distinct(Distinct::All(_)));
        let depth = Depth {
            operators: usize::from(!distinct),
            nodes: 1,
            levels: usize::from(!distinct) + expressions,
        }
        .below(above);
        deepest = deepest.max(depth);
        subqueries.extend(inner.into_iter().map(|plan| (plan, depth)));
        nodes.extend(node.inputs().into_iter().map(|input| (input, depth)));
    }
    Ok(deepest)
}

/// The levels of `expr` and the terms it joins with `AND` and `OR`; the plans of its subqueries
/// are added to `subqueries`.
fn expression_levels(expr: &Expr, subqueries: &mut Vec<Arc<LogicalPlan>>) -> Result<usize> {
    let (mut deepest, mut joined) = (0, 0);
    // With each expression, whether only `AND`, `OR` and `NOT` are above it.
    let mut pending = vec![(expr, 1, true)];
    while let Some((expr, level, logical)) = pending.pop() {
        deepest = deepest.max(level);
        let logical = logical
            && match expr {
                Expr::BinaryExpr(BinaryExpr {
                    op: Operator::And | Operator::Or,
                    ..
                }) => {
                    joined += 1;
                    true
                }
                Expr::Not(_) | Expr::Alias(_) => true,
                Expr::Exists(Exists { subquery, .. })
                | Expr::InSubquery(InSubquery { subquery, .. })
                | Expr::SetComparison(SetComparison { subquery, .. })
                | Expr::ScalarSubquery(subquery) => {
                    subqueries.push(Arc::clone(&subquery.subquery));
                    false
                }
                _ => false,
            };
        expr.apply_children(|child| {
            pending.push((child, level + 1, logical));
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    Ok(deepest + joined)
}

/// The most levels on a path from the root of `plan`, expressions included.
fn physical_levels(plan: &Arc<dyn ExecutionPlan>) -> Result<usize> {
    let mut deepest = 0;
    let mut seen = Seen::default();
    let mut nodes = vec![(plan, Depth::default())];
    while let Some((node, above)) = nodes.pop() {
        let Some(above) = seen.deeper(Arc::as_ptr(node).cast(), above) else {
            continue;
        };
        let mut expressions = 0;
        node.apply_expressions(&mut |expr| {
            expressions = expressions.max(physical_expression_levels(expr));
            Ok(TreeNodeRecursion::Continue)
        })?;
        let depth = Depth {
            operators: 1,
            nodes: 1,
            levels: 1 + expressions,
        }
        .below(above);
        deepest = deepest.max(depth.levels);
        nodes.extend(node.children().into_iter().map(|child| (child, depth)));
    }
    Ok(deepest)
}

fn physical_expression_levels(expr: &Arc<dyn PhysicalExpr>) -> usize {
    let (mut deepest, mut joined) = (0, 0);
    let mut seen = Seen::default();
    let mut pending = vec![(expr, 1, true)];
    while let Some((expr, level, logical)) = pending.pop() {
        // Merged projections share the expressions that they use twice.
        let depth = Depth {
            levels: level,
            ..Depth::default()
        };
        if Arc::strong_count(expr) > 1 && seen.deeper(Arc::as_ptr(expr).cast(), depth).is_none() {
            continue;
        }
        deepest = deepest.max(level);
        let logical = logical
            && expr
                .downcast_ref::<PhysicalBinaryExpr>()
                .is_some_and(|binary| matches!(binary.op(), Operator::And | Operator::Or));
        joined += usize::from(logical);
        pending.extend(
            expr.children()
                .into_iter()
                .map(|child| (child, level + 1, logical)),
        );
    }
    deepest + joined
}

/// The greatest depth that each shared node was reached at: one that is reached by many paths is
/// walked again only from deeper down.
#[derive(Default)]
struct Seen(HashMap<*const (), Depth>);

impl Seen {
    /// The greatest depth of `node`, now that it is reached at `depth`; none if it was as deep.
    fn deeper(&mut self, node: *const (), depth: Depth) -> Option<Depth> {
        let seen = self.0.entry(node).or_default();
        let deepest = seen.max(depth);
        // A root is at no depth, and nothing reaches it again.
        if deepest == *seen && depth != Depth::default() {
            return None;
        }
        *seen = deepest;
        Some(deepest)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use datafusion_expr::{LogicalPlanBuilder, lit};
    use lakeserve_common::stack::{max_nodes, max_operators};

    use super::*;

    fn nested(
        times: usize,
        add: impl Fn(LogicalPlanBuilder) -> Result<LogicalPlanBuilder>,
    ) -> LogicalPlan {
        let mut plan = LogicalPlanBuilder::empty(true);
        for _ in 0..times {
            plan = add(plan).unwrap();
        }
        plan.build().unwrap()
    }

    #[test]
    fn operators_are_limited_but_not_those_that_the_optimizer_removes() {
        let filters = |n| nested(n, |plan| plan.filter(lit(true)));
        lakeserve_common::stack::grow(|| {
            // The empty relation is an operator too.
            assert!(room_to_plan(&filters(max_operators() - 1)).is_ok());
            let error = room_to_plan(&filters(max_operators())).unwrap_err();
            assert!(matches!(&error, DataFusionError::Plan(_)), "{error}");
            let distincts = |n| nested(n, LogicalPlanBuilder::distinct);
            assert!(room_to_plan(&distincts(max_nodes() - 1)).is_ok());
            assert!(room_to_plan(&distincts(max_nodes())).is_err());
        });
    }

    #[test]
    fn plans_that_read_a_known_plan_are_as_deep_as_if_it_was_walked() {
        let mut known = KnownDepths::default();
        let mut plan = Arc::new(nested(1, |plan| plan.filter(lit(true))));
        for _ in 0..50 {
            known.add(&plan).unwrap();
            plan = Arc::new(
                LogicalPlanBuilder::from(Arc::clone(&plan))
                    .filter(lit(1).eq(lit(2)))
                    .unwrap()
                    .distinct()
                    .unwrap()
                    .build()
                    .unwrap(),
            );
            let walked = depth_of(&plan, &KnownDepths::default()).unwrap();
            assert_eq!(depth_of(&plan, &known).unwrap(), walked);
        }
    }
}
