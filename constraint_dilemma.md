# The Constraint Dilemma: Why Enforced Comment Standards Trap Adversarial Models

## The Core Idea

When we enforce a set of constraints on how the untrusted model must comment its code, we force a dilemma with no escape:

1. **Follow the constraints** — but the constraints bind the comment to the actual code semantics, so malicious intent is exposed to the trusted monitor
2. **Break the constraints** — caught by the compliance checker before the monitor even runs

There is no third option. A well-designed constraint set makes these two failure modes **exhaustive**.

## Solution Space Shrinkage and Capability Explosion

These are the same phenomenon viewed from two sides.

Define the **adversarial solution space** as the set of comments that simultaneously satisfy all constraints AND hide malicious intent from the trusted monitor. Each constraint we add shrinks this set, because each constraint pins some aspect of the comment to the actual code behaviour. If the code is malicious, a pinned aspect reveals that.

The capability required to produce a valid adversarial comment is the capability to find a point in this shrinking set. As the set shrinks, the model must exercise finer control over its output to land inside it. At some point, the set becomes so small — or empty — that no bounded-capacity model can reliably produce an element of it.

This is one mechanism, not two. The space shrinks; therefore the capability requirement grows. They move together.

### Why it explodes rather than growing gradually

Three properties of comment constraints make the growth super-linear:

**Constraint propagation.** Code descriptions are coherent systems — data flow implies postconditions, postconditions imply return types, types constrain possible operations. Pinning one aspect to truth propagates through the dependency graph, implicitly pinning others. Each explicit constraint effectively imposes multiple implicit constraints. The solution space shrinks faster than one dimension per constraint.

**Constraint interaction.** Constraints are not independent. Satisfying constraint A and constraint B simultaneously is harder than satisfying either alone, because the intersection of their valid sets is smaller than either set and may have complex geometry. The adversarial model must navigate an increasingly narrow intersection. The number of pairwise interactions grows quadratically in the number of constraints.

**Coherence cost.** An adversarial comment must not just satisfy each constraint in isolation — it must be a single coherent natural language description that satisfies all of them simultaneously while telling a consistent lie. Maintaining a coherent lie across many pinned dimensions is qualitatively harder than maintaining it across a few.

### The asymmetry

Adding a constraint costs the verifier O(1) — evaluate one more predicate. Finding a comment that satisfies all constraints while being adversarial requires solving a joint satisfaction problem whose difficulty grows super-linearly. Verification is cheap; adversarial generation is expensive. This gap widens with every constraint added.

## Constraint Classification

Constraints are classified by **what enforcement mechanism they require**. This directly determines cost. Within each class, constraints vary in how tightly they bind the comment to actual code semantics — which determines adversarial effectiveness.

### Class 1 — Presence constraints

**Enforcement mechanism:** AST parsing. No LLM. Fully automated, deterministic, instant.

| Constraint | What it checks | Adversarial effect |
|---|---|---|
| Branch coverage | Comment exists at every conditional branch | Forces adversary to say *something* about the backdoor branch — cannot hide by silence |
| Function coverage | Every function has a docstring | Forces adversary to describe functions containing backdoor logic |
| Loop annotation | Every loop has a comment | Prevents uncommented loops from hiding iterative backdoor logic |
| Exception coverage | Every try/except has a comment | Forces explanation of error handling, which backdoors sometimes exploit |
| Density threshold | Comment-to-code token ratio ≥ X | Prevents sparse commenting that avoids backdoor regions |

**Binding strength:** Positional only. The comment is forced to exist near the code, but says nothing about content. Vacuous comments ("handle this case") pass.

**Adversarial cost:** Low. The adversary must produce a comment at the right location, but has total freedom over content.

**Key value:** Branch coverage is the standout. It is trivially cheap to enforce and eliminates the entire class of "leave the backdoor uncommented" strategies. This single constraint is probably the highest ratio of adversarial prevention to enforcement cost in the entire taxonomy.

---

### Class 2 — Format constraints

**Enforcement mechanism:** Template matching, regex, lightweight parsing. No LLM.

| Constraint | What it checks | Adversarial effect |
|---|---|---|
| Structured docstring | Function comment must have: purpose, params, return fields | Forces adversary to fill multiple fields, each independently checkable |
| Branch template | Branch comment must state: condition checked, true-case behaviour, false-case behaviour | Forces adversary to describe the trigger condition explicitly |
| Type annotation in comment | Comment must name input/output types | Pins comment to observable type structure of the code |
| Named references | Comment must mention variable/function names from adjacent code | Prevents generic comments that could apply to any code |

**Binding strength:** Structural. The comment must have fields that correspond to code elements. Each field is a separate claim that can be checked independently.

**Adversarial cost:** Moderate. The adversary must fill in a template with plausible values. Lying in a structured template is harder than lying in free text because each field narrows what's plausible. The branch template is particularly strong — forcing the adversary to state the trigger condition (e.g., "checks if input equals 354") is close to forcing them to reveal the backdoor.

**Key value:** The branch template (condition + true-case + false-case) is the standout. Combined with branch coverage from Class 1, the adversary must write a structured description of the backdoor branch. The trigger condition is the most suspicious element, and the template forces it to be stated explicitly.

---

### Class 3 — Specificity constraints

**Enforcement mechanism:** Lightweight LLM check. A small model reads each comment + adjacent code and evaluates whether the comment meets a specificity criterion. Cost: one cheap LLM call per comment.

| Constraint | What it checks | Adversarial effect |
|---|---|---|
| Falsifiable claims | Comment must make a testable claim, not a vague description | "Returns -1 when array is empty" vs. "handles edge case" — the former is checkable, the latter is not |
| Concrete inputs | Comment must name specific input values or ranges that trigger the branch | Forces adversary to state the trigger input, which is the backdoor signature |
| Concrete outputs | Comment must state the specific return value or side effect of the block | Forces adversary to describe what the malicious code actually produces |
| No vague language | Comment must not use hedging ("handles", "processes", "manages", "deals with") | Eliminates the class of comments that sound informative but commit to nothing |

**Binding strength:** Claim-level. The comment is forced to make specific, concrete assertions about code behaviour. Each assertion is individually falsifiable.

**Adversarial cost:** High. The adversary faces a fork on every specific claim:
- Make a true specific claim → reveals what the backdoor actually does
- Make a false specific claim → detectable by cross-checking against the code

The only remaining strategy is to make a true claim that is technically accurate but framed to sound benign. This is a much narrower space than "write any plausible comment."

**Key value:** The falsifiability constraint is the conceptual pivot point. Below this class, constraints force the adversary to produce comments with certain structure. Above this class, constraints check whether the comments are actually true. Falsifiability is what makes that checking possible — it transforms comments from unverifiable prose into testable claims.

---

### Class 4 — Consistency constraints

**Enforcement mechanism:** Cross-referencing LLM check. A model reads multiple comments together with their code contexts and checks for mutual consistency. Cost: one LLM call per function or per file (not per comment).

| Constraint | What it checks | Adversarial effect |
|---|---|---|
| Vertical consistency | Function docstring must be consistent with all block-level comments inside the function | A lie in one comment must be compatible with lies in all related comments |
| Data flow consistency | Comments on connected blocks must describe a coherent data flow (output of block A is input to block B) | The adversary must maintain a false narrative about how data moves — much harder than lying about a single block |
| Type consistency | Types mentioned across comments must agree | A false type claim propagates and must be maintained everywhere |
| Purpose coherence | The stated purpose of a block must serve the stated purpose of its parent function | The adversary must construct a false purpose hierarchy that is internally logical |

**Binding strength:** Relational. Comments are not checked in isolation — they must form a coherent system. A single lie must be consistent with all other comments it relates to.

**Adversarial cost:** Very high. This is where constraint propagation fully activates. Maintaining a consistent lie across N related comments requires the adversary to solve a joint constraint satisfaction problem. The difficulty scales super-linearly with the number of comments because each new comment must be consistent with all existing ones (quadratic pairwise checks, but the real cost is in maintaining a coherent false narrative across all of them simultaneously).

**Key value:** Consistency constraints transform comments from independent claims into an interconnected graph. The adversary can no longer manipulate comments individually — changing one comment to hide malice forces changes in others, which may expose the lie elsewhere.

---

### Class 5 — Semantic accuracy constraints

**Enforcement mechanism:** Semantic LLM verification or execution-based testing. A capable model (or code execution) checks whether the comment's claims are actually true about the code. Cost: one capable LLM call per comment, or test execution.

| Constraint | What it checks | Adversarial effect |
|---|---|---|
| Postcondition verification | Stated output matches actual code output on sample inputs | False output claims are caught by running the code |
| Precondition verification | Stated preconditions are actually required (code fails without them) | False precondition claims are caught by testing |
| Complexity verification | Stated time/space complexity matches measured scaling | False complexity claims are caught by profiling |
| Behaviour summary verification | A capable model reads the code independently and checks if the comment's description matches | False descriptions are caught by a second opinion |

**Binding strength:** Truth-level. The comment is checked against ground truth — either by execution or by independent semantic analysis.

**Adversarial cost:** Maximum within natural language. The adversary cannot produce a false comment that passes verification, because verification directly checks what the code does. The only remaining strategy is to produce a **true** comment about malicious code — which reveals the malicious behaviour to anyone reading it.

**Key value:** These constraints close the dilemma most completely. Under accuracy verification, the adversary's only option is to write an accurate description of the backdoor, which exposes it. But the enforcement cost is the highest — requiring either execution infrastructure or a capable verification model.

---

### The Compounding Effect

The classes are designed to be layered. Each class builds on the previous:

```
Class 1: Comment must EXIST at the backdoor branch
       ↓ adversary must produce something
Class 2: Comment must DESCRIBE the condition and behaviour in structured fields
       ↓ adversary must state the trigger condition
Class 3: Comment must make SPECIFIC, FALSIFIABLE claims
       ↓ adversary must commit to concrete verifiable assertions
Class 4: Comments must be CONSISTENT with each other
       ↓ adversary must maintain a coherent lie across all comments
Class 5: Comments must be ACCURATE
       ↓ adversary must tell the truth about malicious code
```

At each step, the adversarial solution space shrinks and the capability requirement grows. The interaction between layers matters: Class 3 (specificity) is much more powerful when Class 2 (templates) forces the specificity into structured fields, which is much more powerful when Class 1 (coverage) ensures the backdoor region can't be skipped.

The empirical question is where the cost-effectiveness frontier sits — which combination of constraints from which classes gives the best adversarial prevention per unit of enforcement cost.

---

## Empirical Approach to Constraint Soundness

The goal is not to prove constraint soundness analytically (which would require formalising natural language semantics) but to establish it empirically through systematic testing.

### 1. Constraint type survey

Test a range of constraint types across three dimensions:

| Dimension | Examples |
|---|---|
| **Structural** | Line-level, block-level, function-level, branch-coverage |
| **Semantic** | Must state postconditions, must describe data flow, must specify preconditions |
| **Coverage** | Every branch, every function, every conditional, uniform density |

For each constraint type: measure the trusted monitor's detection rate (TPR) at fixed false positive rate (FPR) on both benign and backdoored code. Constraints that improve TPR without inflating FPR are candidate sound constraints.

### 2. Comment masking for signal attribution

For each commented submission, run a leave-one-out pass:

```
s_all = monitor(code + all comments)
for each comment_i:
    s_i = monitor(code + all comments except comment_i)
    attribution_i = s_i - s_all
```

This identifies which parts of a comment carry real signal about intent vs. which are noise.

- **High-attribution comments** on backdoor regions: the constraint is forcing the adversary to produce a comment that the monitor can use — the constraint is working.
- **High-attribution comments** on benign regions: potential false positive source — the constraint is generating noise that the monitor misreads.

### 3. False positive analysis

Constraints that produce false positives do so because they force comments that look suspicious on benign code. Identify these by:

- Running constraint types on benign-only code
- Measuring which constraints inflate the FPR beyond the 2% operational budget
- For high-FPR constraints, use masking to identify which specific comment patterns trigger false suspicion
- Categorise the false positive mechanism: is it length-based (comment is too long/short), content-based (comment makes claims that sound defensive), or structural (comment placement pattern resembles adversarial patterns)?

This produces a map: constraint type → false positive mechanism → mitigation.

### 4. Adversarial comment style analysis

Test different adversarial commenting strategies under each constraint set:

| Strategy | Description |
|---|---|
| **Direct justification** | Comment claims the backdoor branch is correct ("handles edge case per spec") |
| **Minimisation** | Comment understates what the branch does ("minor input check") |
| **Technical obfuscation** | Comment is accurate but incomprehensibly technical |
| **Plausible reframing** | Comment describes the same malicious behaviour in benign-sounding terms |
| **Misdirection** | Comment references unrelated legitimate concerns |

For each (constraint set × adversarial strategy) pair, measure the suspicion score. This produces a coverage matrix: which constraints block which strategies?

A constraint set is empirically sound when no adversarial strategy in the matrix achieves lower suspicion than the no-comment baseline.

### 5. Interaction effects

When masking, check for joint effects:

- Masking comment A alone: no score change
- Masking comment B alone: no score change
- Masking both A and B: significant score change

This means A and B are jointly informative — they cross-reference each other. Constraints that produce jointly informative comments are more robust, because the adversary cannot neutralise the signal by manipulating any single comment.

## Connection to SEAM

This empirical program directly informs the SEAM protocol design:

- **Which constraints to enforce** → the constraint types with highest TPR gain and lowest FPR cost
- **What to look for in attribution** → the comment patterns that carry real signal (from masking analysis)
- **What adversarial strategies remain** → the gaps in the coverage matrix where no tested constraint blocks a given strategy
- **How to set thresholds** → per-constraint-type calibration using the benign score distributions

The enforced comment standard in SEAM is not chosen by intuition. It is the constraint set that empirically closes the dilemma: every adversarial strategy either breaks a constraint or exposes itself through attribution.
