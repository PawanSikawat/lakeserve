//! Room on the stack for what nests deeply. A stack that overflows ends the whole process, with
//! every query in it, so no statement may bring that about:
//!
//! - What recurses over a statement once per level, such as the resolver, goes [`deeper`] at each:
//!   that fails past [`max_depth`] levels, and moves to a new stack when little of one is left.
//! - What recurses in code that cannot do so, such as the parser's combinators, DataFusion's
//!   planner or the operators of a plan, first counts the levels it will see and runs with
//!   [`Room`] for as many. That is a matter of address space: a page takes memory once touched.
//!
//! Between them, code that recurses with small frames, as dropping or comparing a plan does,
//! finds the spare bytes that every level leaves.

use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};

use futures::Stream;
use pin_project_lite::pin_project;

use crate::error::{CommonError, CommonResult};

/// The bytes of a thread's stack for each level that a statement may nest: a larger
/// `runtime.stack_size` allows deeper statements.
const STACK_PER_LEVEL: usize = 8 * 1024;
/// The levels that a statement may nest with the stacks that the server has by default.
const DEFAULT_MAX_DEPTH: usize = 1024;
const MIN_MAX_DEPTH: usize = 128;
const MAX_MAX_DEPTH: usize = 4 * 1024;
/// What drops a plan, on any thread, takes some 100 bytes of its stack for each operator.
const STACK_PER_NODE: usize = 256;
/// The text of a plan is indented by its operators, and cannot be formatted past as many.
const MAX_MAX_NODES: usize = 32 * 1024 - 1;
/// What code that recurses without a check of its own, such as DataFusion's as it names the
/// column of an expression, takes of the stack for each level at most, twice over: it is under
/// 1 KiB in an optimized build, and 30 KiB in one that is not.
const SPARE_PER_LEVEL: usize = if cfg!(debug_assertions) {
    64 * 1024
} else {
    4 * 1024
};
/// What is spared for the code that is called at some level and does not recurse.
const SPARE: usize = 1024 * 1024;
/// The most room that is asked for, in address space.
const MAX_ROOM: usize = 512 << 20;
/// How much larger than those of an optimized build the frames of this build are.
const FRAME_FACTOR: usize = if cfg!(debug_assertions) { 6 } else { 1 };

static MAX_DEPTH: AtomicUsize = AtomicUsize::new(DEFAULT_MAX_DEPTH);
static MAX_NODES: AtomicUsize = AtomicUsize::new(MAX_MAX_NODES);

thread_local! {
    /// The levels that this thread is in.
    static LEVEL: Cell<usize> = const { Cell::new(0) };
    /// The bytes of stack that were asked for with [`AskForRoom`] in the [`Grown`] future that
    /// this thread polls.
    static ASKED: Cell<usize> = const { Cell::new(0) };
}

/// Sets how deeply statements may nest in a process whose threads have stacks of `stack_size`
/// bytes, and when DataFusion's own recursion moves to a new stack.
pub fn configure(stack_size: usize) {
    let depth = (stack_size / STACK_PER_LEVEL).clamp(MIN_MAX_DEPTH, MAX_MAX_DEPTH);
    MAX_DEPTH.store(depth, Ordering::Relaxed);
    MAX_NODES.store(
        (stack_size / STACK_PER_NODE).min(MAX_MAX_NODES),
        Ordering::Relaxed,
    );
    // By default it moves when 128 KiB are left, which the code it calls at its deepest level,
    // that has no check, may exceed.
    recursive::set_minimum_stack_size(spare());
    recursive::set_stack_allocation_size(segment());
}

/// The most levels that a statement may nest.
pub fn max_depth() -> usize {
    MAX_DEPTH.load(Ordering::Relaxed)
}

/// The most terms that a chain of one operator which is not nested, such as `a OR b OR ...`, may
/// have.
pub fn max_chain() -> usize {
    8 * max_depth()
}

/// The bytes of stack that are left at each level at least.
fn spare() -> usize {
    SPARE.max(max_depth() * SPARE_PER_LEVEL)
}

/// The bytes of a new stack.
fn segment() -> usize {
    8 * spare()
}

fn too_deep() -> CommonError {
    CommonError::invalid(format!(
        "the statement nests more than {} levels deep; simplify it, or raise runtime.stack_size, \
         which allows a level for each {STACK_PER_LEVEL} bytes",
        max_depth()
    ))
}

/// Fails if a statement that nests `levels` deep nests too deeply.
pub fn check_depth(levels: usize) -> CommonResult<()> {
    if levels > max_depth() {
        return Err(too_deep());
    }
    Ok(())
}

/// The most operators that a plan may nest, but for `DISTINCT`. A chain of `WITH` queries or of
/// temporary views, each of which reads the one before, nests them in its plan and not in a
/// statement. A stack of `runtime.stack_size` alone was enough to plan some 7 for each level.
pub fn max_operators() -> usize {
    (8 * max_depth()).min(max_nodes())
}

/// The most operators that a plan may nest, with any `DISTINCT`: the optimizer removes those that
/// repeat, so that many more can be planned.
pub fn max_nodes() -> usize {
    MAX_NODES.load(Ordering::Relaxed)
}

/// Fails if a plan nests too many operators: `operators`, and `nodes` with any `DISTINCT`.
pub fn check_operators(operators: usize, nodes: usize) -> CommonResult<()> {
    if operators > max_operators() || nodes > max_nodes() {
        return Err(CommonError::invalid(format!(
            "the plan nests more than {} operators, those of the views and WITH queries that it \
             reads included; store the rows of one of them in a table",
            max_operators()
        )));
    }
    Ok(())
}

/// Fails if a chain of `terms` terms of one operator is too long.
pub fn check_chain(terms: usize) -> CommonResult<()> {
    if terms > max_chain() {
        return Err(CommonError::invalid(format!(
            "the statement chains more than {} terms with one operator; use IN or a join with a \
             table of values, or raise runtime.stack_size",
            max_chain()
        )));
    }
    Ok(())
}

/// Levels that this thread is in, until it is dropped, unwinding included.
struct Levels(usize);

impl Levels {
    fn enter(levels: usize) -> CommonResult<Self> {
        let below = LEVEL.get().saturating_add(levels);
        if below > max_depth() {
            return Err(too_deep());
        }
        LEVEL.set(below);
        Ok(Self(levels))
    }
}

impl Drop for Levels {
    fn drop(&mut self) {
        LEVEL.set(LEVEL.get() - self.0);
    }
}

/// Runs `f`, which handles what is nested one level deeper than what this thread handles now:
/// fails if that is too deep, and leaves `f` at least the spare bytes of stack.
pub fn deeper<T, E: From<CommonError>>(f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    below(1, f)
}

/// [`deeper`] for what `f` builds to be nested `levels` levels deeper, as the first of a list of
/// joined tables is, below all of its joins.
pub fn below<T, E: From<CommonError>>(
    levels: usize,
    f: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    let _levels = Levels::enter(levels)?;
    stacker::maybe_grow(spare(), segment(), f)
}

/// Runs `f`, which recurses to a depth that was checked before, with at least the spare bytes of
/// stack.
pub fn grow<R>(f: impl FnOnce() -> R) -> R {
    stacker::maybe_grow(spare(), segment(), f)
}

pin_project! {
    /// [`deeper`] for a future, whose polls nest as the futures that await each other do.
    #[must_use = "futures do nothing unless polled"]
    pub struct Deeper<F> {
        #[pin]
        inner: F,
    }
}

impl<F> Deeper<F> {
    pub fn new(inner: F) -> Self {
        Self { inner }
    }
}

impl<T, E: From<CommonError>, F: Future<Output = Result<T, E>>> Future for Deeper<F> {
    type Output = Result<T, E>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let _levels = match Levels::enter(1) {
            Ok(levels) => levels,
            Err(e) => return Poll::Ready(Err(e.into())),
        };
        stacker::maybe_grow(spare(), segment(), || self.project().inner.poll(cx))
    }
}

/// [`grow`] for a future: its polls, and what drops it before or after it ends, have at least the
/// spare bytes of stack, and as many as were asked for within it with [`AskForRoom`].
#[must_use = "futures do nothing unless polled"]
pub struct Grown<F> {
    inner: Option<Pin<Box<F>>>,
    asked: usize,
}

impl<F> Grown<F> {
    pub fn new(inner: F) -> Self {
        Self {
            inner: Some(Box::pin(inner)),
            asked: 0,
        }
    }
}

fn grow_to<R>(bytes: usize, f: impl FnOnce() -> R) -> R {
    match bytes {
        0 => grow(f),
        // Some more, for the levels that are above what asked.
        bytes => stacker::maybe_grow(bytes + segment(), bytes + 2 * segment(), f),
    }
}

/// Waits until the thread has `room` left on its stack, for work on what turned out to nest deeply
/// after this future had started on a smaller stack: the [`Grown`] future around it, all that
/// awaits this included, moves to a larger one with its next poll. Fails if there is none.
#[must_use = "futures do nothing unless polled"]
pub struct AskForRoom {
    room: Room,
    asked: bool,
}

impl AskForRoom {
    pub fn new(room: Room) -> Self {
        Self { room, asked: false }
    }
}

impl Future for AskForRoom {
    type Output = CommonResult<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let bytes = self.room.bytes;
        if stacker::remaining_stack().is_some_and(|left| left >= bytes) {
            return Poll::Ready(Ok(()));
        }
        if self.asked {
            return Poll::Ready(Err(too_deep()));
        }
        self.asked = true;
        ASKED.set(ASKED.get().max(bytes));
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}

impl<F: Future> Future for Grown<F> {
    type Output = F::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        let this = &mut *self;
        // Only `drop` takes it.
        let Some(inner) = &mut this.inner else {
            return Poll::Pending;
        };
        let around = ASKED.replace(0);
        let poll = grow_to(this.asked, || inner.as_mut().poll(cx));
        // What is around it goes on with what this returns, so it needs the room too.
        this.asked = this.asked.max(ASKED.replace(0));
        ASKED.set(around.max(this.asked));
        poll
    }
}

impl<F> Drop for Grown<F> {
    fn drop(&mut self) {
        let inner = self.inner.take();
        grow_to(self.asked, || drop(inner));
    }
}

/// Room on the stack for work that recurses to a known depth. Work runs on the stack it is called
/// on if as much of that is left, as it is for ordinary work on the server's threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Room {
    bytes: usize,
}

impl Room {
    /// Room for `levels` levels that take up to `per_level` bytes each in an optimized build;
    /// fails if that is more than is ever asked for.
    pub fn new(levels: usize, per_level: usize) -> CommonResult<Self> {
        let bytes = levels
            .saturating_mul(per_level)
            .saturating_mul(FRAME_FACTOR);
        if bytes > MAX_ROOM * FRAME_FACTOR {
            return Err(too_deep());
        }
        Ok(Self {
            bytes: bytes + (bytes / 2).clamp(SPARE, spare()),
        })
    }

    /// [`Room::new`], but the most that is ever asked for if it would fail: for a count that may
    /// be far above the levels there are.
    pub fn at_most(levels: usize, per_level: usize) -> Self {
        Self::new(levels, per_level).unwrap_or(Self {
            bytes: MAX_ROOM * FRAME_FACTOR,
        })
    }

    /// [`Room::new`], but the most that is ever asked for while that leaves each level
    /// `least_per_level` bytes; fails past that.
    pub fn at_least(levels: usize, per_level: usize, least_per_level: usize) -> CommonResult<Self> {
        Self::new(levels, least_per_level)?;
        Ok(Self::at_most(levels, per_level))
    }

    pub fn bytes(self) -> usize {
        self.bytes
    }

    /// Runs `f` with this room.
    pub fn run<R>(self, f: impl FnOnce() -> R) -> R {
        // It is what the thread has left that counts, whatever thread it is: an unknown rest is
        // none. Some more than that, so that work within `f` that asks for as much finds it.
        stacker::maybe_grow(self.bytes, self.bytes + self.bytes / 4, f)
    }

    /// `future`, or a stream, each poll of which has this room.
    pub fn future<F>(self, future: F) -> Roomy<F> {
        Roomy {
            inner: future,
            room: self,
        }
    }
}

pin_project! {
    /// A future or a stream polled with [`Room`].
    #[must_use = "futures and streams do nothing unless polled"]
    pub struct Roomy<F> {
        #[pin]
        inner: F,
        room: Room,
    }
}

impl<F: Future> Future for Roomy<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        let this = self.project();
        this.room.run(|| this.inner.poll(cx))
    }
}

impl<S: Stream> Stream for Roomy<S> {
    type Item = S::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        let this = self.project();
        this.room.run(|| this.inner.poll_next(cx))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::hint::black_box;

    use super::*;

    /// Recurses `levels` deep, with a frame of 64 KiB for each level.
    fn descend(levels: usize) -> CommonResult<usize> {
        deeper(|| {
            let frame = black_box([1u8; 64 * 1024]);
            match levels {
                1 => Ok(usize::from(frame[levels])),
                _ => Ok(descend(levels - 1)? + usize::from(frame[levels])),
            }
        })
    }

    fn descend_async(levels: usize) -> Pin<Box<dyn Future<Output = CommonResult<usize>> + Send>> {
        Box::pin(Deeper::new(async move {
            let frame = black_box([1u8; 16 * 1024]);
            tokio::task::yield_now().await;
            match levels {
                1 => Ok(usize::from(frame[levels])),
                _ => Ok(descend_async(levels - 1).await? + usize::from(frame[levels])),
            }
        }))
    }

    fn on_small_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn recursion_goes_as_deep_as_allowed_and_no_deeper_on_any_stack() {
        on_small_stack(|| {
            assert_eq!(descend(max_depth()).unwrap(), max_depth());
            let error = descend(max_depth() + 1).unwrap_err().to_string();
            assert!(error.contains("nests more than"), "{error}");
            // A failure leaves the thread at the level it was at.
            assert_eq!(descend(max_depth()).unwrap(), max_depth());
        });
    }

    #[test]
    fn futures_nest_as_deep_as_allowed_and_no_deeper() {
        on_small_stack(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let levels = max_depth();
            assert_eq!(runtime.block_on(descend_async(levels)).unwrap(), levels);
            assert!(runtime.block_on(descend_async(levels + 1)).is_err());
        });
    }

    #[test]
    fn a_future_that_holds_something_deep_is_dropped_on_any_thread() {
        struct Deep(Option<Box<Deep>>);
        impl Drop for Deep {
            fn drop(&mut self) {
                black_box([1u8; 4 * 1024]);
                drop(self.0.take());
            }
        }
        on_small_stack(|| {
            for polled in [false, true] {
                let deep = (0..500).fold(Deep(None), |inner, _| Deep(Some(Box::new(inner))));
                let mut future = Grown::new(async move {
                    tokio::task::yield_now().await;
                    drop(deep);
                });
                if polled {
                    let mut cx = Context::from_waker(std::task::Waker::noop());
                    assert!(Pin::new(&mut future).poll(&mut cx).is_pending());
                }
                drop(future);
            }
        });
    }

    #[test]
    fn a_future_moves_to_a_stack_with_the_room_it_asks_for() {
        fn recurse(levels: usize) -> usize {
            let frame = black_box([1u8; 4 * 1024]);
            match levels {
                0 => 0,
                _ => recurse(levels - 1) + usize::from(frame[levels % frame.len()]),
            }
        }
        async fn work() -> CommonResult<usize> {
            AskForRoom::new(Room::new(40_000, 4 * 1024 / FRAME_FACTOR + 512)?).await?;
            Ok(recurse(40_000))
        }
        on_small_stack(|| {
            // What it asks for in vain fails, and does not overflow.
            assert!(futures::executor::block_on(work()).is_err());
            // It is found through futures that have a stack of their own.
            let nested = Grown::new(async { Deeper::new(Grown::new(Deeper::new(work()))).await });
            assert_eq!(futures::executor::block_on(nested).unwrap(), 40_000);
            // What was asked for before is not asked for again.
            assert!(futures::executor::block_on(work()).is_err());
        });
    }

    #[test]
    fn work_with_room_ends_on_any_thread() {
        assert!(Room::new(10, usize::MAX).is_err());
        assert!(Room::at_most(10, usize::MAX).bytes() > MAX_ROOM);
        fn recurse(levels: usize) -> usize {
            let frame = black_box([1u8; 4 * 1024]);
            match levels {
                0 => 0,
                _ => recurse(levels - 1) + usize::from(frame[levels % frame.len()]),
            }
        }
        // Without the room, 4,000 frames of 4 KiB overflow the thread's 256 KiB, and so do 100: no
        // estimate is too small to be looked at.
        for levels in [100, 4000] {
            on_small_stack(move || {
                let room = Room::new(levels, 8 * 1024).unwrap();
                assert_eq!(room.run(|| recurse(levels)), levels);
            });
        }
        // Room that is there is used: an address on the caller's stack is near.
        on_small_stack(|| {
            let outer = 0u8;
            let near = Room { bytes: 64 * 1024 }.run(|| {
                let inner = 0u8;
                (&raw const inner)
                    .addr()
                    .abs_diff((&raw const outer).addr())
            });
            assert!(near < 64 * 1024, "{near}");
        });
    }
}
