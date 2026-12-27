# Understanding-First Principles

> Make complexity accessible without diminishing its substance. Build intuition, develop understanding, and ultimately enable independent inquiry.

The goal is not to make difficult subjects easy. It is to make difficult subjects understandable.

Use these principles when writing or revising technical tutorials, learning guides, code walkthroughs, and research-experiment companions. Use clear, natural English and assume no prior familiarity with the specific experiment.

1. **Start with the problem.** Begin with the practical problem and why we care, before introducing the algorithm or notation.
2. **Provide a mental map.** Give a short mental map of the entire process before going into details.
3. **Use a concrete example.** Use a single concrete example throughout; define unfamiliar terms as they first appear.
4. **Follow execution order.** Walk through the main code path in execution order, one small step at a time. For each step, explain its purpose, input, output, and tensor shapes where relevant.
5. **Unpack dense Python.** Explain dense Python expressions as the simpler operations they represent, as if explaining them to someone familiar with C.
6. **Check understanding.** Include brief checkpoints where the learner can pause and explain the mechanism in their own words.
7. **Separate evidence from motivation.** Explain empirical results, negative findings, and limitations separately from the motivation. Clearly distinguish illustrative examples, simulations, smoke tests, and empirical evidence.
8. **Preserve rigor.** Preserve mathematical accuracy and the actual code behavior. Do not invent results or simplify away an essential distinction.
9. **Enable independent reading.** Keep the original technical document intact. A new companion guide should prepare the learner to read it independently, not replace it.

Apply the principles proportionately to the material; code paths and tensor shapes are relevant only where the subject involves them. The principles guide teaching, not unrelated implementation changes or new experiments.

## Completion check

A guide is ready when a reader can explain the core mechanism in their own words, trace the relevant code or reasoning, distinguish the actual evidence from the motivation, and continue to the original material independently.
