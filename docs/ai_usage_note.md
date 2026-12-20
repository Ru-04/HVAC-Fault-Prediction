# AI usage note (DRAFT, to be reviewed and rewritten by the candidate)

**Tool:** Claude Code (Claude Sonnet 5.5) in VS Code.

**Extent:** the AI wrote the code, tests, notebooks, figures and drafts of all documents, and ran them. I set the
requirements, made the decisions below and reviewed the data stage. **The feature, modelling, evaluation and report
stages were run by the AI without step-by-step review by me, under a written authorisation with fixed rules.**

| Date | AI was used for | What I decided, changed or corrected |
|------|-----------------|--------------------------------------|
| 2026-12-19 | Reading the assignment; drafting scope and milestones | Approved the dataset length and use of the sample rows, adding requirements on healthy periods, recovery and fault coverage per split |
| 2026-12-20 | Environment setup; data generation specification | Chose Python 3.12; ruled out changing Windows security settings; set the false alert objective (0.5 per month, 1 as trade-off); committed to three models; required a final specification review |
| 2026-12-20 | Generator, cleaning, exploration | Did not approve the first data review: required harmless dips in fault-free periods, the output-per-load analysis and ablation, an explanation of a 0.95 score, a breakdown of good readings removed, re-validation and version control |
| 2026-12-20 | Data review, second round | Approved data version 2; ruled out changing the data to improve model results; set the rules for the remaining work (frozen models, seed-100 data untouched, report weak results as they are) |
| 2026-12-20 | Features, models, evaluation, robustness test, documents | Authorised to run autonomously. **Add here what you check, change or correct when you review it** |

## Mistakes the AI made that were found and fixed

Found by the AI's own tests and checks unless stated:

- A cleaning score counted flagged vibration readings as removed.
- A figure showed recovery after repair as a harmless "efficiency dip".
- Two new tests assumed cleaner behaviour that did not exist.
- LSTM scaling indexed rows as columns. The run failed while its wrapper script reported success.
- A result could not be saved because of a number type; the alert loop was slow and was rewritten, with a test against
  the old version.
- An empty test log was at first put down to the wrong cause; it was Windows running out of virtual memory.
- The run instructions left out a script that a notebook depends on. Found by the clean rebuild.
- Documents called the LSTM highest on average precision without saying that simple rules matched or nearly matched it.
  Found in the final consistency check.
- A working note linked false alerts to harmless dips; against the base rate the link is weak.

Raised by me at the data review: no harmless dips in training, too little explanation of two very high scores, and good
readings removed by cleaning.

> Before submission: rewrite this in your own words and add your own corrections. The assignment asks what **you**
> changed, so do not submit it unless the right-hand column is true.
