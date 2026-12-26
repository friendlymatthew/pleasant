# JSON parsing on Apple M5 Pro

## Guarded parent search

The JSON graph uses `find_previous_if` for depths above one. Depth zero has no parent and depth one has parent index zero in a valid document. All tokens still participate in the block summaries. This removes search traversal for shallow tokens without compacting the input or adding dispatches.

The table compares fresh builds before and after this change on the same machine. The resident and checked columns are elapsed milliseconds. The search columns give GPU microseconds for the entire parent stage, including block summaries, from separate `graph.profile()` runs.

| Input | Resident before | Resident after | Checked before | Checked after | Search before | Search after |
|---|---:|---:|---:|---:|---:|---:|
| hits_sample | 0.409 | 0.403 | 0.609 | 0.611 | 39.2 | 32.6 |
| hits_500 | 1.779 | 1.740 | 2.148 | 2.115 | 505.4 | 478.8 |
| mixed | 2.265 | 1.543 | 2.626 | 1.900 | 975.4 | 200.2 |
| sparse | 1.299 | 1.301 | 1.680 | 1.665 | 268.9 | 245.0 |
| dense | 4.290 | 1.566 | 4.698 | 1.906 | 2905.5 | 233.0 |
| large | 6.412 | 6.278 | 7.074 | 6.815 | 1771.5 | 1605.4 |
| nested | 4.339 | 4.275 | 4.699 | 4.618 | 2920.7 | 2873.8 |

Each number is the median of six process medians. Each process warmed up five times and measured 21 runs per mode. The two release binaries ran in alternating order, rotating the fixtures between rounds. Both versions validated every input and reported equal token counts and dispatch counts.

The resident graph took 63.5% less time for dense and 31.9% less for mixed. Both improved in all six rounds. The nested control wraps the dense array in one more array so almost every token still needs a search. Its elapsed time changed little. The sparse input has few tokens relative to its byte count and saw no consistent resident improvement.

To reproduce the baseline, use `depths.find_previous(MinI32, |a, b| a.lt(b))` for step 5 and rebuild. The remaining sections record the original unguarded benchmark.

## Original parser comparison

simdjson led on five of six fixtures. serde_json led on the sparse string array. With upload and validation status included, Pleasant beat serde_json on Hits 500, mixed objects and the larger Hits array. Returning the tape to the CPU erased that advantage on mixed objects.

## Median elapsed time in milliseconds

| Input | Bytes | Tokens | simdjson DOM | serde_json Value | Pleasant resident | Pleasant checked | Pleasant host tape |
|---|---:|---:|---:|---:|---:|---:|---:|
| hits_sample | 69,114 | 12,661 | 0.030 | 0.208 | 0.408 | 0.612 | 0.806 |
| hits_500 | 1,228,981 | 211,001 | 0.435 | 3.579 | 1.773 | 2.100 | 3.173 |
| mixed | 1,048,553 | 395,681 | 0.593 | 3.088 | 2.262 | 2.585 | 3.827 |
| sparse | 1,048,577 | 4,097 | 0.133 | 0.126 | 1.300 | 1.619 | 2.333 |
| dense | 1,048,577 | 1,048,577 | 2.135 | 3.439 | 4.268 | 4.592 | 6.527 |
| large | 4,915,924 | 844,001 | 1.813 | 14.314 | 6.220 | 6.851 | 11.180 |

All three Pleasant columns include validation. Resident measures graph submission through GPU completion on previously uploaded input. Checked includes uploading fresh bytes into the existing input buffer and reading back both error offsets. Host tape also calls `to_vec()` on the dynamic tape, which copies the full buffer capacity to staging before collecting live entries.

The CPU parsers materialize values. Pleasant produces token kinds, byte spans, depths and parent indices. It leaves strings and numbers encoded in the source. These outputs support different downstream workflows.

## Where time goes

The following separate experiment timed graphs ending after each indicated step. Each partial graph time is the median of three process-local medians of 21 runs after five warmups. The last column uses the resident measurement above. Differences between columns estimate the elapsed cost of extending the graph, including changes in fusion and scheduling.

| Input | Through depth (ms) | Through parents (ms) | Through tape (ms) | With validation (ms) |
|---|---:|---:|---:|---:|
| hits_sample | 0.241 | 0.265 | 0.295 | 0.408 |
| hits_500 | 0.691 | 0.959 | 1.040 | 1.773 |
| mixed | 0.610 | 1.532 | 1.637 | 2.262 |
| sparse | 0.596 | 0.667 | 0.714 | 1.300 |
| dense | 0.605 | 3.403 | 3.586 | 4.268 |
| large | 2.298 | 3.312 | 3.567 | 6.220 |

For Hits 500, adding validation costs about 0.73 ms and adding parent lookup costs 0.27 ms. For dense, the parent search adds about 2.80 ms. Every depth-one token in a valid single-root document has parent zero. Skipping the search for that case is worth testing on flat arrays. For Hits, first investigate combining the two byte-level validation scans.

## GPU timestamps by stage in microseconds

Each cell is a median from separate `graph.profile()` runs. Multiple GPU passes can overlap, and timestamp instrumentation changes scheduling. Summing these cells overstates wall time. Use the partial graph measurements above for elapsed costs.

| Stage | hits_sample | hits_500 | mixed | sparse | dense | large |
|---|---:|---:|---:|---:|---:|---:|
| 00 Quote transitions | 32.7 | 230.0 | 200.0 | 199.5 | 199.7 | 1016.4 |
| 01 Boundary masks | 24.3 | 106.3 | 103.1 | 82.0 | 81.7 | 389.2 |
| 02 Compact starts | 15.1 | 35.8 | 33.2 | 32.0 | 32.1 | 106.8 |
| 03 Token depths | 25.0 | 164.9 | 250.9 | 141.1 | 148.7 | 636.0 |
| 04 Parent search | 39.3 | 498.5 | 977.9 | 271.1 | 2975.5 | 1905.3 |
| 05 Compact ends | 15.2 | 43.3 | 49.1 | 40.0 | 38.7 | 155.6 |
| 06 Build tape | 3.7 | 41.4 | 121.7 | 18.8 | 174.7 | 261.5 |
| 07 Grammar and literals | 12.2 | 99.4 | 183.0 | 84.5 | 197.9 | 219.0 |
| 08 Token start scan | 27.3 | 202.3 | 213.3 | 167.4 | 2458.1 | 1470.0 |
| 09 Non-digit scan | 26.0 | 386.7 | 945.3 | 156.0 | 677.8 | 976.9 |
| 10 Materialize string states | 4.0 | 117.3 | 127.0 | 82.5 | 196.0 | 291.0 |
| 11 Byte validation | 24.9 | 233.9 | 243.9 | 179.9 | 185.7 | 864.7 |
| Dispatches | 39 | 42 | 39 | 42 | 42 | 46 |

## Reproduction

The local fixtures in `/private/tmp/pleasant-lab` are the previously prepared SlurpJSON Hits arrays (30, 500 and 2,000 rows), repeated mixed objects, an array of 2,048 strings of 509 bytes each, and an array of 524,288 zeroes. The inputs and simdjson sources are external to the repository.

Each comparison measurement is the median of five process medians with five warmups and 21 measured runs per process. Input order rotated between rounds. Times exclude disk I/O, graph compilation, device creation and explicit result destruction. simdjson 3.12.3 reused its parser and padded input. serde_json 1.0.157 parsed a byte slice. CPU array lengths agreed for each fixture. The GPU returned success on all fixtures.

To repeat one round, point `SIMD` at a simdjson single-header distribution and `DATA` at the JSON arrays.

```sh
SIMD=/private/tmp/pleasant-lab/competitors
DATA=/private/tmp/pleasant-lab
cargo build --release --example json
clang++ -O3 -DNDEBUG -mcpu=native -std=c++17 -I"$SIMD" examples/json/simdjson.cpp "$SIMD/simdjson.cpp" -o target/release/simdjson-bench
for name in hits_sample hits_500 mixed sparse dense large
do
    target/release/simdjson-bench "$DATA/$name.json"
    target/release/examples/json --bench "$DATA/$name.json"
done
```

The benchmark flag times the full parser and prints stage and dispatch profiles. The partial graph experiment used temporary builds that compiled only `depths`, `parents` or `tape` and waited for GPU completion after each submission.
