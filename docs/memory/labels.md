# Label quality

We compared the Qwen3-32B judge with `math_verify` on Skywork-OR1-Math-7B rollouts: 100.0% agreement
on AIME 2024 and OlymMATH (Hard), 99.8% on AMO-Bench, but 87.1% on BRUMO 2025 (not used in the paper).

Of the 495 BRUMO disagreements, 493 were answers that the judge accepted and `math_verify` rejected.
Those we inspected were formatting: `\dfrac` against `\frac`, spacing, set notation.

**So:** do not relabel with a symbolic checker. It would lower accuracy for reasons unrelated to
mathematics and shift every downstream number.
