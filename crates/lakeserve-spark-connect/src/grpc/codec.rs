//! The codec of the Spark Connect service: that of `tonic_prost`, but that a message which nests
//! too deeply is refused before it is decoded, as decoding one recurses, and so does whatever
//! drops it. A stack that overflows ends the process.

use lakeserve_common::stack::{Room, max_depth};
use prost::Message;
use prost::bytes::Buf;
use tonic::Status;
use tonic::codec::{BufferSettings, Codec, DecodeBuf, Decoder};
use tonic_prost::{ProstCodec, ProstEncoder};

/// The most bytes of stack that decoding a level of messages takes.
const BYTES_PER_LEVEL: usize = 4 * 1024;
/// The levels of messages that a plan has for each level that a statement may nest: two for each
/// term of a chain of one operator, that clients nest and that is not converted by recursion.
const LEVELS_PER_LEVEL: usize = 12;

/// The most levels of messages that a request may nest.
fn max_levels() -> usize {
    LEVELS_PER_LEVEL * max_depth()
}

/// The room for what recurses over any message that is decoded.
pub(crate) fn room_for_messages() -> Room {
    Room::at_most(max_levels(), BYTES_PER_LEVEL)
}

#[derive(Debug, Clone)]
pub struct NestedCodec<T, U>(ProstCodec<T, U>);

impl<T, U> Default for NestedCodec<T, U> {
    fn default() -> Self {
        Self(ProstCodec::default())
    }
}

impl<T, U> Codec for NestedCodec<T, U>
where
    T: Message + Send + 'static,
    U: Message + Default + Send + 'static,
{
    type Encode = T;
    type Decode = U;
    type Encoder = ProstEncoder<T>;
    type Decoder = NestedDecoder<U>;

    fn encoder(&mut self) -> Self::Encoder {
        self.0.encoder()
    }

    fn decoder(&mut self) -> Self::Decoder {
        NestedDecoder(std::marker::PhantomData)
    }
}

#[derive(Debug, Clone)]
pub struct NestedDecoder<U>(std::marker::PhantomData<U>);

impl<U: Message + Default> Decoder for NestedDecoder<U> {
    type Item = U;
    type Error = Status;

    fn decode(&mut self, buf: &mut DecodeBuf<'_>) -> Result<Option<U>, Status> {
        // The message is in memory whole: this takes a reference to it.
        let message = buf.copy_to_bytes(buf.remaining());
        let max = max_levels();
        let levels = levels(&message, max).ok_or_else(|| {
            Status::invalid_argument(format!(
                "the plan nests more than {max} levels of messages deep; simplify it, or raise \
                 runtime.stack_size"
            ))
        })?;
        let room = Room::new(levels, BYTES_PER_LEVEL)
            .map_err(|e| Status::invalid_argument(e.to_string()))?;
        room.run(|| U::decode(message))
            .map(Some)
            // As `tonic_prost` maps it.
            .map_err(|e| Status::internal(e.to_string()))
    }

    fn buffer_settings(&self) -> BufferSettings {
        BufferSettings::default()
    }
}

/// How deeply the messages in `message` nest at most; none if that is more than `max` levels.
///
/// The bytes do not say which of the fields that have a length are messages, so all that look like
/// one count, as some text and data may for a few levels. Each byte is read once.
fn levels(message: &[u8], max: usize) -> Option<usize> {
    /// What a level is open to: an end known from its length, or the end tag of a group.
    enum Open {
        Until(usize),
        Group,
    }

    let mut deepest = 0;
    let mut at = 0;
    let mut open = vec![Open::Until(message.len())];
    // The end of the innermost message with a length.
    let mut ends = vec![message.len()];
    while let Some(&end) = ends.last() {
        if at >= end {
            // Groups that are open here do not end, which decoding fails on.
            while let Some(Open::Group) = open.pop() {}
            ends.pop();
            continue;
        }
        let field = varint(message, &mut at, end).and_then(|tag| match tag & 7 {
            0 => varint(message, &mut at, end).map(|_| None),
            1 => skip(&mut at, 8, end),
            2 => {
                let length = usize::try_from(varint(message, &mut at, end)?).ok()?;
                let inner = at.checked_add(length).filter(|inner| *inner <= end)?;
                Some(Some(Open::Until(inner)))
            }
            3 => Some(Some(Open::Group)),
            4 => matches!(open.last(), Some(Open::Group)).then(|| {
                open.pop();
                None
            }),
            5 => skip(&mut at, 4, end),
            _ => None,
        });
        match field {
            Some(None) => {}
            Some(Some(inner)) => {
                if let Open::Until(end) = inner {
                    ends.push(end);
                }
                open.push(inner);
                deepest = deepest.max(open.len() - 1);
                if deepest > max {
                    return None;
                }
            }
            // No message: text, or data.
            None => at = end,
        }
    }
    Some(deepest)
}

fn skip<T>(at: &mut usize, bytes: usize, end: usize) -> Option<Option<T>> {
    *at += bytes;
    (*at <= end).then_some(None)
}

fn varint(message: &[u8], at: &mut usize, end: usize) -> Option<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let byte = *message.get(*at).filter(|_| *at < end)?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spark::connect::expression::{ExprType, Literal, UnresolvedFunction, literal};
    use crate::spark::connect::{Expression, LocalRelation};

    fn nested(depth: usize) -> Expression {
        let literal = ExprType::Literal(Literal {
            data_type: None,
            literal_type: Some(literal::LiteralType::Integer(1)),
        });
        let mut expr = Expression {
            common: None,
            expr_type: Some(literal),
        };
        for _ in 0..depth {
            expr.expr_type = Some(ExprType::UnresolvedFunction(UnresolvedFunction {
                function_name: "abs".to_string(),
                arguments: vec![expr.clone()],
                ..Default::default()
            }));
        }
        expr
    }

    #[test]
    fn levels_are_those_of_the_messages() {
        for depth in [0, 1, 7, 50] {
            // An expression holds a function, which holds an expression; the last holds a literal.
            let bytes = nested(depth).encode_to_vec();
            assert_eq!(levels(&bytes, 200), Some(2 * depth + 1), "{depth}");
        }
        assert_eq!(levels(&nested(50).encode_to_vec(), 100), None);
        assert_eq!(levels(&[], 0), Some(0));
    }

    #[test]
    fn groups_count_as_levels() {
        let bytes = [vec![0x0b; 1000], vec![0x0c; 1000]].concat();
        assert_eq!(levels(&bytes, 1000), Some(1000));
        assert_eq!(levels(&bytes, 999), None);
        assert_eq!(levels(&vec![0x0b; 1 << 20], 1000), None);
    }

    #[test]
    fn data_that_is_no_message_is_not_refused() {
        for data in [
            vec![0xff; 1 << 16],
            vec![0; 1 << 16],
            b"**********".repeat(1 << 12),
            (0..1 << 16).map(|i| ((i * 7919) >> 3) as u8).collect(),
        ] {
            let relation = LocalRelation {
                data: Some(data),
                schema: Some("a INT".to_string()),
            };
            assert!(levels(&relation.encode_to_vec(), 200).is_some());
        }
    }
}
