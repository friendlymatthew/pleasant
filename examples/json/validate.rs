use crate::{
    strings::{ESCAPED, OUTSIDE},
    tape::TapeEntry,
    token::{
        self, ARRAY_END, ARRAY_START, COLON, COMMA, FALSE, NULL, OBJECT_END, OBJECT_START, STRING,
        TRUE, UNKNOWN,
    },
};
use pleasant::{BufferExpr, Expr};

pub(super) const VALID: u32 = u32::MAX;

const EMPTY: TapeEntry = TapeEntry {
    start: u32::MAX,
    end: u32::MAX,
    depth: 0,
    parent: u32::MAX,
    kind: UNKNOWN,
};

fn value(kind: Expr<'_, u32>) -> Expr<'_, bool> {
    kind.eq(OBJECT_START) | kind.eq(ARRAY_START) | kind.ge(STRING)
}

// check each token and the transition to its successor
pub(super) fn token_error<'a>(
    i: Expr<'a, u32>,
    entries: BufferExpr<'a, TapeEntry>,
    bytes: BufferExpr<'a, u8>,
) -> Expr<'a, u32> {
    let [previous, current, next] = entries.window::<3>(i, EMPTY);
    let parent = entries.get(current.parent).unwrap_or(EMPTY).kind;
    let object = parent.eq(OBJECT_START);
    let array = parent.eq(ARRAY_START);
    let kind = current.kind;
    let last = (i + 1).eq(entries.len());

    let key = object & kind.eq(STRING) & (previous.kind.eq(OBJECT_START) | previous.kind.eq(COMMA));
    let closing = kind.eq(OBJECT_END) | kind.eq(ARRAY_END);
    let matched = (kind.ne(OBJECT_END) | object) & (kind.ne(ARRAY_END) | array);
    let root = i.ne(0) | value(kind);
    let span = current.start.le(current.end) & current.end.lt(bytes.len());

    let valid = root & matched & span & kind.ne(UNKNOWN) & literal(current, bytes);
    let error = valid.then(VALID).otherwise(current.start);

    // a complete root must end the document, even when it is a scalar
    let complete = closing
        .then(current.depth.eq(1))
        .otherwise(current.depth.eq(0));
    let after_value = complete.then(last).otherwise(
        !last & (next.kind.eq(COMMA) | next.kind.eq(OBJECT_END) | next.kind.eq(ARRAY_END)),
    );
    let mut follows = key.then(!last & next.kind.eq(COLON)).otherwise(after_value);

    follows = kind
        .eq(OBJECT_START)
        .then(next.kind.eq(STRING) | next.kind.eq(OBJECT_END))
        .otherwise(follows);
    follows = kind
        .eq(ARRAY_START)
        .then(value(next.kind) | next.kind.eq(ARRAY_END))
        .otherwise(follows);
    follows = kind
        .eq(COLON)
        .then(object & value(next.kind))
        .otherwise(follows);
    follows = kind
        .eq(COMMA)
        .then((object & next.kind.eq(STRING)) | (array & value(next.kind)))
        .otherwise(follows);

    error.min(follows.select(VALID, last.select(bytes.len(), next.start)))
}

fn literal<'a>(entry: Expr<'a, TapeEntry>, bytes: BufferExpr<'a, u8>) -> Expr<'a, bool> {
    let mut valid = entry.kind.lt(TRUE);

    for (kind, word) in [(TRUE, &b"true"[..]), (FALSE, b"false"), (NULL, b"null")] {
        let mut exact = (entry.end - entry.start + 1).eq(word.len() as u32);

        for (offset, &ch) in word.iter().enumerate() {
            exact = exact & bytes.get(entry.start + offset as u32).unwrap_or(0).eq(ch);
        }

        valid = valid | (entry.kind.eq(kind) & exact);
    }

    valid
}

pub(super) fn digit(byte: Expr<'_, u8>) -> Expr<'_, bool> {
    byte.ge(b'0') & byte.le(b'9')
}

fn number<'a>(
    i: Expr<'a, u32>,
    start: Expr<'a, u32>,
    marker: Expr<'a, u32>,
    bytes: BufferExpr<'a, u8>,
) -> Expr<'a, bool> {
    let [prev, byte, next] = bytes.window::<3>(i, 0);
    let exponent = |b: Expr<'a, u8>| b.eq(b'e') | b.eq(b'E');
    let sign = |b: Expr<'a, u8>| b.eq(b'-') | b.eq(b'+');

    let first = i.eq(start) | (i.eq(start + 1) & prev.eq(b'-'));
    let leading_zero = first & byte.eq(b'0') & digit(next);
    let signed = (byte.eq(b'-') & i.eq(start)) | (sign(byte) & exponent(prev));

    // the previous non-digit distinguishes integer, fraction and exponent digits
    let integer = marker.le(start);
    let mantissa = integer | bytes.get(marker).unwrap_or(0).eq(b'.');
    let point = byte.eq(b'.') & integer & digit(prev) & digit(next);
    let power = exponent(byte) & mantissa & digit(prev) & (digit(next) | sign(next));

    (digit(byte) & !leading_zero) | (signed & digit(next)) | point | power
}

fn escape<'a>(
    i: Expr<'a, u32>,
    states: BufferExpr<'a, u32>,
    bytes: BufferExpr<'a, u8>,
) -> Expr<'a, bool> {
    let byte = bytes.get(i).unwrap_or(0);
    let mut unicode = byte.eq(b'u');

    for offset in 1..=4u32 {
        let ch = bytes.get(i + offset).unwrap_or(0);
        let lower = ch | 32u8;

        unicode = unicode & (digit(ch) | (lower.ge(b'a') & lower.le(b'f')));
    }

    // only a real escape can supply the other half of a surrogate pair
    let surrogate = |j: Expr<'a, u32>| {
        let first = bytes.get(j + 1).unwrap_or(0) | 32u8;
        let second = bytes.get(j + 2).unwrap_or(0) | 32u8;
        let prefix = states.get(j).unwrap_or(OUTSIDE).eq(ESCAPED)
            & bytes.get(j).unwrap_or(0).eq(b'u')
            & first.eq(b'd');
        let high = (second.ge(b'8') & second.le(b'9')) | (second.ge(b'a') & second.le(b'b'));
        let low = second.ge(b'c') & second.le(b'f');

        (prefix & high, prefix & low)
    };

    let (high, low) = surrogate(i);
    let mut valid = unicode & (!high | surrogate(i + 6).1) & (!low | surrogate(i - 6).0);

    for &ch in b"\"\\/bfnrt" {
        valid = valid | byte.eq(ch);
    }

    valid
}

fn utf8<'a>(i: Expr<'a, u32>, bytes: BufferExpr<'a, u8>) -> Expr<'a, bool> {
    let [prev, byte, next] = bytes.window::<3>(i, 0);
    let continuation = byte.ge(0x80) & byte.le(0xbf);
    let required = prev.ge(0xc2)
        | bytes.get(i - 2).unwrap_or(0).ge(0xe0)
        | bytes.get(i - 3).unwrap_or(0).ge(0xf0);

    // reject truncated and overlong sequences, surrogates and values above u+10ffff
    let extra = byte.ge(0xf0).select(3u32, byte.ge(0xe0).select(2u32, 1));
    let lead = byte.ge(0xc2)
        & byte.le(0xf4)
        & (i + extra).lt(bytes.len())
        & (byte.ne(0xe0) | next.ge(0xa0))
        & (byte.ne(0xed) | next.lt(0xa0))
        & (byte.ne(0xf0) | next.ge(0x90))
        & (byte.ne(0xf4) | next.lt(0x90));

    required.then(continuation).otherwise(byte.lt(0x80) | lead)
}

pub(super) fn byte_error<'a>(
    i: Expr<'a, u32>,
    start_plus_one: Expr<'a, u32>,
    marker: Expr<'a, u32>,
    states: BufferExpr<'a, u32>,
    bytes: BufferExpr<'a, u8>,
) -> Expr<'a, u32> {
    let byte = bytes.get(i).unwrap_or(0);
    let state = states.get(i).unwrap_or(OUTSIDE);
    let start = start_plus_one - 1;
    let first = bytes.get(start).unwrap_or(0);
    let numeric = (digit(first) | first.eq(b'-')) & !token::is_delimiter(byte);
    let outside = !numeric | number(i, start, marker, bytes);
    let inside = state
        .eq(ESCAPED)
        .then(escape(i, states, bytes))
        .otherwise(byte.ge(0x20));
    let valid = state.eq(OUTSIDE).then(outside).otherwise(inside) & utf8(i, bytes);

    let empty = (i + 1).eq(bytes.len()) & start_plus_one.eq(0);
    empty.select(0u32, valid.select(VALID, i))
}

#[cfg(test)]
mod tests {
    use super::VALID;
    use crate::token::tests::test_graph;
    use anyhow::Result;
    use pleasant::{Buffer, Gpu};

    // pad with json whitespace to replay one graph across different documents
    fn compare(documents: &[&[u8]]) -> Result<()> {
        let gpu = Gpu::new()?;
        let len = documents.iter().map(|doc| doc.len()).max().unwrap();
        let input = Buffer::<u8>::zeros(&gpu, len)?;
        let graph = test_graph(&input)?;

        for &doc in documents {
            let mut padded = doc.to_vec();
            padded.resize(len, b' ');
            input.copy_from_slice(&padded)?;

            let (_, tokens, raw) = graph.run()?;
            let error = tokens.to_vec()?[0].min(raw.to_vec()?[0]);
            let expected = serde_json::from_slice::<serde_json::Value>(doc).is_ok();

            assert_eq!(error == VALID, expected, "offset {error}, input {doc:?}");
        }

        Ok(())
    }

    #[test]
    fn grammar_and_literals_match_serde() -> Result<()> {
        compare(&[
            b" ",
            b" \t\r\n",
            b"{}",
            b"[]",
            b" [ true, false , null ] ",
            br#"{"a":[],"a":{},"b":"c"}"#,
            b"true",
            b"null",
            b"false",
            b"tru",
            b"falsee",
            b"nUll",
            b"NULL",
            b"truefalse",
            b"nul\0",
            b"[",
            b"}",
            b"[}",
            b"{]",
            b"{[()]}",
            b"[]{}",
            b"0 true",
            b"1,2",
            b"[,1]",
            b"[1,]",
            b"[1 2]",
            b"[1,,2]",
            b"[[] []]",
            b"[1:2]",
            br#"{"a":1,}"#,
            br#"{"a" 1}"#,
            br#"{"a":}"#,
            br#"{true:0}"#,
            br#"{"a":"b":0}"#,
            br#"{"a":0 "b":1}"#,
            br#"{"a":[1,2}"#,
            br#"["one""two"]"#,
            br#"{"a":{}}}"#,
            b"//comment\n0",
            b"0\x0c",
        ])
    }

    #[test]
    fn numbers_match_serde() -> Result<()> {
        compare(&[
            b"0",
            b"-0",
            b"10",
            b"-0.01",
            b"1.0e+02",
            b"1E-03",
            b"10e0",
            b"[-1.2e3,0,15.010,3E-5]",
            b"00",
            b"01",
            b"-01",
            b"--1",
            b"+1",
            b"0x1",
            b"1.",
            b".1",
            b"-.2",
            b"1.e0",
            b"1.2.3",
            b"1e",
            b"1e-",
            b"1e2e3",
            b"1e+2.0",
            b"1.2E-3e4",
            b"1-2",
            b"1 2",
            b"1a",
            b"2_0",
            b"NaN",
            b"Infinity",
            b"-Infinity",
            b"[1e+,0]",
            b"[10,02]",
            b"1e--2",
        ])
    }

    #[test]
    fn escapes_and_surrogates_match_serde() -> Result<()> {
        compare(&[
            br#""\"\\\/\b\f\n\r\t""#,
            br#""\u0000\uD7ff\ue000""#,
            br#""\uD83D\uDE00""#,
            br#""\\uD800""#,
            br#""\ud800\udc00\udbff\udfff""#,
            br#""\ud800""#,
            br#""\udc00""#,
            br#""\ud800\u0041""#,
            br#""\\ud800\udc00""#,
            br#""\ud800\\udc00""#,
            br#""\u123""#,
            br#""\u12xz""#,
            br#""\v""#,
            br#""\x20""#,
            b"\"a\nb\"",
            b"\"\0\"",
            b"\"unfinished",
            b"\"escape\\",
            b"\"\\\"",
        ])
    }

    #[test]
    fn utf8_matches_serde() -> Result<()> {
        compare(&[
            r#""é猫🐈""#.as_bytes(),
            b"\"\xc2\x80\"",
            b"\"\xf4\x8f\xbf\xbf\"",
            b"\"\xed\x9f\xbf\"",
            b"\"\xe0\xa0\x80\"",
            b"\"\x80\"",
            b"\"\xc0\x80\"",
            b"\"\xe0\x9f\xbf\"",
            b"\"\xed\xa0\x80\"",
            b"\"\xf0\x80\x80\x80\"",
            b"\"\xf4\x90\x80\x80\"",
            b"\"\xf5\x80\x80\x80\"",
            b"\"\xe2\x82\"",
            b"\"\xff\"",
            b"\"\xc2x\"",
            b"\"\xf0\x90\x80",
            b"\xef\xbb\xbfnull",
        ])
    }

    #[test]
    fn byte_mutations_match_serde() -> Result<()> {
        let mut documents = Vec::new();

        for seed in [
            br#"{"a":[1,true,"x"]}"#.as_slice(),
            br#"[-2.3e+4,"\u00ff"]"#,
        ] {
            for i in 0..seed.len() {
                for &ch in b"0.e-\"\\:,] }\x00\x80" {
                    let mut doc = seed.to_vec();
                    doc[i] = ch;
                    documents.push(doc);
                }
            }
        }

        compare(&documents.iter().map(Vec::as_slice).collect::<Vec<_>>())
    }

    #[test]
    fn validation_crosses_workgroup_boundaries() -> Result<()> {
        let mut documents = Vec::new();

        for suffix in [r#"\ud83d\ude00""#, r#"\ud83d\ud800""#, "🐈\"", r#"\u0x00""#] {
            documents.push(format!("\"{}{}", "a".repeat(252), suffix));
        }

        for suffix in ["e-02", "e+2e3", ".1", ".0.1"] {
            documents.push(format!("0.{}{}", "0".repeat(253), suffix));
        }

        compare(&documents.iter().map(String::as_bytes).collect::<Vec<_>>())
    }

    #[test]
    fn reports_the_earliest_error_on_replay() -> Result<()> {
        let gpu = Gpu::new()?;
        let input = Buffer::<u8>::zeros(&gpu, 5)?;
        let graph = test_graph(&input)?;

        for (doc, expected) in [
            (b"[1,] ", 3),
            (b"[1,2}", 4),
            (b"[1,2 ", 5),
            (b"1 2  ", 2),
            (b"\"\\x\" ", 2),
            (b"[0x,]", 2),
            (b"     ", 0),
            (b"[1,2]", VALID),
        ] {
            input.copy_from_slice(doc)?;

            let (_, tokens, raw) = graph.run()?;
            assert_eq!(
                tokens.to_vec()?[0].min(raw.to_vec()?[0]),
                expected,
                "{doc:?}"
            );
        }

        Ok(())
    }
}
