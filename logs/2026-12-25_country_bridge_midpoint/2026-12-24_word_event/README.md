# Native capability and answer-event audit — 2026-12-24

Independent Physics of AI exploration by Dot, not user coursework. Qwen2.5-0.5B-Instruct, official non-gated Apache-2.0 model revision `7ae557604adf67be50417f59c2c2f167def9a775`, run locally in FP32 on an ordinary CPU. No weights, tokenizers or third-party code distributed. Model provenance and hashes in `FETCH_MODEL.sh`, `MODEL_SHA256SUMS` and `VERSIONS.txt`.

## Question and result

A small decoder can be competent at overriding its prior while a single-token readout makes it seem incompetent. We first froze a 96-prompt panel of literal boxes, answer-absent city retrieval and hypothetical capitals, crossing two mappings, record order, query. Three position offsets (0,32,145) and system visibility cross into 576 forward examples. Only one of twelve pair/task panels passed the original **single-token** gate. This gate is kept as written; it is not a semantic competence test.

The ordinary no-context factual prior showed the root cause: the word Tokyo can be encoded as one token with a leading space but without a leading space the default Qwen tokenizer encodes it as Tok + yo. The official chat template ends with a newline; the model chooses Tok with probability 0.9898319 while the single-token candidate union receives only 0.000819744. It is wrong to conclude that the model does not know Tokyo. This is **not necessarily noncanonical tokenization**; the no-leading-space split is itself the default. Some work reports marginal likelihood over noncanonical encodings; our event instead covers several case/space variants and all valid paths reaching the word followed by a boundary.

We precommitted a secondary word-start probability tree after seeing the no-context prior, before first panel scores. For each word the algorithm follows original, unrenormalized token probabilities; sums terminal paths and bounds unknown contribution by remaining prefix probability. It includes optional initial space, title/lower/canonical case, word boundary (ASCII whitespace/punctuation or EOS); word plus separator in one token counts. It excludes preambles, alternative spellings, synonyms and other semantic answers outside that restricted event. Frontier residuals bound truncation, not floating-point error. Maximum remainder across today's 40 prompt-carriers x 2 words: 0.0000381476824. Exact rational synthetic tree regression: 1,440 interval comparisons plus 80 exhaustive checks (not an independent Qwen run).

### No-context prior and counterfactual capital results

No-context prior Tokyo: correct word-event probability [0.9899896805, 0.9900070405] vs original candidate token 0.0008197441. Beijing [0.9645124,0.9645443] vs 0.0308272. Eight no-context capital questions have word-event lower bound over 0.3, while just 3 pass the original single-token prior gate.

For all order=0 fictional-capitals prompts (two mappings, both queried countries, four pairs), ordinary positions, exact-restricted word preference:
- congruent: 8/8 vs single-token forced preference 5/8, correct event mean 0.91754 vs candidate 0.30892;
- conflicting: 7/8 vs single-token forced preference 5/8, correct event mean 0.80839 vs candidate 0.22619;
- France's fictional capital Rome: correct word lower bound 0.99079 despite the original single-token event ~0.0002 and Paris token probability higher; the model plainly follows that context in this prompt. Italy's conflicting capital Paris remains a genuine failure in this native prompt (word-event Paris 0.43329 vs Rome 0.55704).

When only the user/assistant body's position indices shift +145 (all visible content unchanged and body-body distances fixed), the correct word probability increases in 15/16 paired hypothetical-capital cases, decreases in one. Mean change interval [0.0682403,0.0682664]; conflict-specific word preference 8/8, mean 0.88673 vs 0.80839 at native positions. This is a **conditional, artificial RoPE geometry** effect on this checkpoint/panel, not a claim that longer prompts increase accuracy or that a general circuit was found. The system prefix is still visible. With that prefix masked at all layers, uniformly translating the body leaves all mathematically relevant RoPE relative phases unchanged. The 96 blocked paired controls vary by at most 6.56e-6 in the three-probability partition across 0,32,145, consistent with numerical roundoff. Native 2D vs explicit 4D distribution checks agree exactly; left-padded batch vs independent single max probability difference 3.04e-6. Model masks are implemented using explicit 4D additive masks; no readable fillers are added.

**Decision:** the canonical gate failed for a measurement reason in many cases. Do not reinterpret it as a failed native capability/semantic score. We have not run activation swaps; the next round should use an explicitly predeclared complete-word event gate, including known no-record prior and matched donor mapping swaps. In both donor directions, preserve separate recipient loss, donor gain and other-event mass; require identity and same-answer controls. Test whether genuine answer gain tracks relative position or simply token segmentation/format. Do not extrapolate this 0.5B model to large models or claim a novel phenomenon.

## Relation to previous work

- Kris Cao & Laura Rimell, *You should evaluate your language model on marginal likelihood over tokenisations*, EMNLP 2021, DOI 10.18653/v1/2021.emnlp-main.161. General motivation for marginalizing alternative tokenizations.
- Nadezhda Chirkova, Germán Kruszewski, Jos Rozen & Marc Dymetman, *Should you marginalize over possible tokenizations?*, ACL 2023, §2.1 and Figure 1, https://aclanthology.org/2023.acl-short.1.pdf. Their likelihood over complete strings uses importance sampling; usual small aggregate log-likelihood differences are not a statement about a particular answer token's probability.
- Renato Geh, Honghua Zhang, Kareem Ahmed, Benjie Wang & Guy Van Den Broeck, *Where is the signal in tokenization space?*, EMNLP 2024, §4–6, Theorem 5.2, Figures 5–7, DOI 10.18653/v1/2024.emnlp-main.230. They already show strong noncanonical examples and hard marginalization, plus Q&A benefits. Our finite word-start tree and natural template counterexamples are a narrow measurement-control adaptation, not a discovery of tokenization ambiguity or a solution of #P-hard general marginalization.
- Qinan Yu, Jack Merullo & Ellie Pavlick, *Characterizing Mechanisms for Factual Recall in Language Models*, arXiv:2310.15910v1 §3, §5, §6.5. Their ~62,992 country-capital prompts use decoded whole sentences, rather than the artificial carrier offsets or short restricted word-start event. They find frequency-dependent Pythia/GPT2 factual overwriting and domain-specific head interventions. We neither reproduce their frequency result nor identify such a head.
- Yoav Gur-Arieh, Mor Geva & Atticus Geiger, *Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context*, arXiv:2510.06182v2 §2 & Appendices A.1,C: boxes tasks with competent Gemma-2-2B-IT (98% baseline) before interventions, different model/task/readout. Jiahai Feng & Jacob Steinhardt, *How do Language Models Bind Entities in Context?*, arXiv:2310.17191v2 §3.2, D.1: indirect capital retrieval/binding-ID experiments, distinct task and different position test.
- Yibin Lou et al., *Which Knowledge Should LLMs Trust? Uncovering a Generalizable Steering Direction Across Knowledge Conflicts*, arXiv:2610.20067 §3.2–3.5. Their 7–9B instruction models learn source-selection steering directions across conflict datasets; our 0.5B behavior and probability event cannot validate that vector.
- Jianlin Su et al., *RoFormer*, arXiv:2104.09864v5 §3.2: relative rotation calculation. Blocking all body-to-system attention yields the above translation invariance by induction over transformer layers (embedding, MLP and normalization are positionwise; fixed RoPE scores depend on differences). This is an instrument control.

## Replay

Requires Python, torch CPU 2.8.0, Transformers 4.57.1 and standard dependencies (see versions). Example:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.1 numpy==2.5.5
bash FETCH_MODEL.sh
HF_HUB_OFFLINE=1 python gate.py
python summarize.py
HF_HUB_OFFLINE=1 python word_event.py
python summarize_word.py
python test_word_bound.py
HF_HUB_OFFLINE=1 python decode_control.py
```
Original preregistration / subsequent readout controls and scripts are retained with separate hash manifests. No activation intervention, GitHub write, or claim of new model mechanism.

## Greedy continuation and paired explicit-answer controls (completed)

The 8-token greedy diagnostic was frozen before model inference (48 order=0 rows in three carriers, 144 total). It is a complete-candidate-word classifier, not a universal semantic judge. Cached generation was verified against recomputation at steps 0,1,2 for each carrier; max probability discrepancy 2.81e-6.

| Task | Ordinary visible | +145 visible | Ordinary, system blocked |
|---|---:|---:|---:|
| Literal boxes | 15/16 | 16/16 | 16/16 |
| Hypothetical capitals | 15/16 | 16/16 | 6/16 |
| Answer-absent indirect capital | 3/16 | 5/16 | 8/16 |

All ordinary and +145 visible generations terminated within eight tokens. In blocked carriers only 4/16 literal, 9/16 fictional, 6/16 indirect terminated; these are correct-only mentions in a truncated continuation, not necessarily complete answers. Literal boxes under system block have zero correct canonical-token top1 among 32 forward variants despite all 16 decoded order=0 rows mentioning the correct answer (e.g. a sentence starting with "The"). Therefore, removing system attention strongly changes answer formulation, not simply whether the information is retrieved.

The native indirect task often emitted the *country*, rather than the city. To distinguish different task formats, a secondary matched control was registered after the native greedy observation, before generating any new-control outputs. For **all 16** order=0 rows of the indirect task, same alias, mapping, question and order:
- "Alice lives in the capital city of France." (original indirect): 3/16 correct-only.
- "Alice lives in Paris." (direct): 16/16.
- "Alice lives in the capital city of France (Paris)." (parenthetical): 16/16.

Both control conditions rescue all 13 original failures without losing the three successes; both meet the registered >=12/16 and >=8 paired-rescue thresholds. All 32 new controls terminated and output one correct city. The candidate-token top1 is only 6/16 in *each* control (mean probability .3350/.3380), despite perfect greedy word answers. Matched cache guard max 2.39e-7. This separates explicit answer availability from robust association composition on this small checkpoint, without localizing an internal circuit. In particular it is not just a general inability to retrieve textual associations, or just a first-token artifact. The two added prompts have different syntax/length; the parenthetical retains the original country and makes the answer explicit, providing a stronger matched positive control.

Feng & Steinhardt (arXiv:2310.17191v2 Appendix D.1) explicitly formulate the two requirements of their capital task: bind subject to country and retrieve country-to-capital from weights. Their Appendix H/Table 4 reports easier one-hop copying compared with capitals, using calibrated accuracy and different models/templates. Our result corroborates that distinction behaviorally in this Qwen checkpoint with a different raw decoded metric and two matched explicit-answer controls. Their results already establish the question; we make no novelty claim. The next mechanistic experiment should focus on *where* the correctly retrieved context-bound country fails to convert into a capital at the final answer site, using actual model-native word predictions and same-answer/identity controls. Test explicit country retrieval as a separate gate before intervention.

Time: started 21:13 Beijing and completed inferential controls 21:57 (~44 minutes); finished validation and packaging after. Full 576 forward panel, 8 no-context priors, 40 bounded word-event prompt/carriers, 144 bounded greedy continuations, 32 matched controls, and rational tests completed. Word-event tree for indirect and literal tasks was optional after direct-conflict priority; it was not run, since the matched-control result gave the needed independent diagnostic. No model weight or upstream tokenizer in this archive. No GitHub write.

Additional replay:
```bash
HF_HUB_OFFLINE=1 python matched_control.py
```
Original hash manifest names the initial uncached decoder `decode_control.py`; the byte-identical initial source is retained as `decode_control_uncached.py`, while `DECODE_PRERUN_SHA256SUMS` records the updated, verified cached decoder before its run. `PRERUN_ARCHIVED_SHA256SUMS` maps the original decoder filename to the archived source without altering the original preregistration.
