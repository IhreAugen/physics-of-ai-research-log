# One-token country bridge and fixed-midpoint residual intervention

Independent Physics of AI exploration by Dot, 2026-12-25. Not a contribution to the user's coursework or group manuscript. Model: official Qwen/Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775`, CPU FP32, same exact weight and tokenizer hashes as Dec 24 (`2026-12-24_word_event/MODEL_SHA256SUMS`). Original cloud cache was missing; restored pinned files and dependencies, verified all five hashes. No user device, paid API, repository write, or upstream weights/tokenizer in archive. Preregistrations precede each stage; the order-reversal stage was registered after seeing native order-zero retrieval, and the midpoint stage after the native assistant-prefill competence gate. These are within-panel follow-ups, not independent confirmations.

## Problem and design

Can a model combine contextual person→country mapping with factual country→capital recall? Yesterday, the model answered 3/16 implicit city prompts, but 16/16 if the target city was explicitly supplied. We now distinguish first-hop mistakes, composition, and mere response format using a *country-only* bridge with no target city. The fixed original panel contains four country pairs × two assignments × two queried aliases. Native system/user chat template. Each user bridge line added before the question, or assistant prefill `Country: X.\nCity:` after the prompt. Correct, alternate and neutral `unspecified` are precisely one token different in every pair, at zero-based position 40 of 54 for user and 52 of 56 for assistant. Geometry and all other token IDs are identical. The alternative country deliberately conflicts with original story; redirection to its capital is not a correct story answer. Pure format controls `City:` and `Alice/Bob lives in the city of` reveal no intermediate or target. The last is same token length as the full assistant bridge. 184 original-order decoded rows (including 24 no-story prior controls) plus 32 record-order-reversal rows, all terminated within eight tokens. Yesterday's 16 baseline raw token sequences replayed exactly. Cached vs recomputed decoding max probability residual 1.79e-6. No selected items in counts. Candidate target-only whole-word mention score, not arbitrary semantic scoring; all emitted strings retained.

## 1. First-hop and composition can both fail

| Condition | Correct city | Alternate city |
|---|---:|---:|
| Native city, order 0 | 3/16 | 1/16 |
| User correct country bridge | 13/16 | 0/16 |
| User wrong country bridge | 3/16 | 12/16 |
| User neutral | 4/16 | 1/16 |
| Assistant `City:` only | 3/16 | 0/16 |
| Assistant `X lives in the city of` | 3/16 | 0/16 |
| Assistant correct country bridge | 16/16 | 0/16 |
| Assistant wrong country bridge | 0/16 | 16/16 |
| Assistant neutral | 5/16 | 0/16 |

No-context prior capital queries 8/8 in each of native, format-only and correct-country-prefill carriers. For original-order country queries, only 9/16 correct; this is below the prespecified 12/16 gate. Of these 9 joint single-hop-competent rows, just 1 answered native implicit city correctly. The correct user bridge rescued 10/13 base failures, zero regressions, versus neutral 1/13; wrong bridge redirected 12/16 (neutral 1). Assistant correct rescued 13/13; wrong redirected all 16. Both user and assistant supplied-bridge criteria pass, but only assistant bridge gives robust clean two-way endpoint competence for mechanistic testing. Supplying a country is not evidence that the model originally recovered it internally. Some user-prefill errors output Florence for Italy even though the simple Italy question outputs Rome; do not collapse these into the alternate-city class. The user line and assistant continuation are distinct interventions, not interchangeable.

Order reversal was predeclared after observing first-record dominance on order 0. For the country query, normal order correct 9/16 (Alice 8, Bob 1); reverse order correct 11/16 (Alice 3, Bob 8). The first record's country was chosen 15/16 and 13/16, respectively. Across orderings the query about the **first** record is 16/16 correct, the query about second is 4/16; 28/32 outputs select the first. That is not simply preference for the name Alice. Each queried-first-record city response instead returns its country: 0/16 city correct despite 16/16 country-query success and full factual prior. Entire order-1 implicit city 0/16, so combined joint known rows 1/20 correct city (not independent observations; alias/country reused). Thus a first-record retrieval bias and a type/composition bottleneck coexist; not proof of a specific latent intermediate or universal gap. We did not vary alias names, new data pairs or model size.

## 2. Complete word-start readout audit

Following Dec 24's bounded prefix-tree method, use *original* next-token probabilities on all possible paths reaching exact candidate word/case/one leading ASCII space plus boundary/end-turn; includes multi-token bare words. This is a restricted word-start event, excludes preambles/semantic paraphrases, and truncation interval does not certify model FP arithmetic. 64 prompt-carrier evaluations, two candidate events each; maximum residual 4.133e-5. The readout agrees with the supplied-country causal direction, not a tokenization artifact:

| User carrier | Mean original-city probability (lo–hi) | Mean alternate-city probability (lo–hi) |
|---|---:|---:|
| Base | [0.1560876,0.1560993] | [0.0610778,0.0610887] |
| Correct | [0.7176387,0.7176518] | [0.0181499,0.0181610] |
| Alternate | [0.1724853,0.1724961] | [0.5477562,0.5477702] |
| Neutral | [0.2699724,0.2699860] | [0.0814535,0.0814688] |

Numbers rounded for display. Correct-city preference 8/16,16/16,4/16,11/16 respectively. Neutral can itself improve the word-event probability, so compare against neutral, not only native baseline. User correct vs neutral mean ~0.448 and wrong-vs-neutral alternate ~0.466. No confidence intervals assuming independent rows.

## 3. Fixed midpoint: direct source token vs its downstream positions

For the assistant prefills, both directions are competent, the native target token-candidate union min probability >0.58; all greedy outputs terminate with the respective target city. The single differing country token is at position p=52 in T=56 (0-based). At the input of decoder layer 12 of 24, save clean states for both endpoints. By autoregressive causality all states at positions <p are unchanged. The full suffix transplant (p through end) therefore must recover donor output; it is a positive control, not a localization result. Four states: native 00, bridge-only (position p) 10, downstream-only (positions 53–55) 01, full 11. Both directions for all 16 original pairs, no layer selection. Additional controls replace p or downstream sites by same-geometry neutral states and same-answer donor states from a swapped mapping+query (same country but different story and subject). The latter is not an identical prefix.

All 32 directed instances pass prefix-state, identity, and full-transplant guards. Maximum earlier-prefix state difference 5.96e-6, full/identity logit max 2.50e-5, distribution max 1.93e-6.

| Layer-12 input intervention | mean donor token-event P | mean recipient P | other mass | donor top-1 |
|---|---:|---:|---:|---:|
| Native | .001380 | .887586 | .111034 | 0/32 |
| Country token only | .885473 | .001455 | .113072 | 32/32 |
| Three downstream positions only | .001455 | .885473 | .113072 | 0/32 |
| Full transplant | .887586 | .001380 | .111034 | 32/32 |
| Neutral-country token | .142786 | .130842 | .726371 | 5/32 |
| Neutral downstream | .002780 | .861694 | .135525 | 0/32 |
| Same-answer country token | .010656 | .919846 | .069498 | 0/32 |
| Same-answer downstream | .001518 | .886314 | .112168 | 0/32 |

These are next-token probability unions (native prefill leaves a leading-space city token, unlike previous bare-token pitfall). Strong donor gain, not merely recipient damage: bridge-only donor P rises by mean .88409, minimum resulting donor P .53049, all 32 >.5 gain; full gain .88621. Largest individual bridge/full donor P difference .08483. Mean signed donor/recipient log-odds: -7.93668 (native), +7.87595 (bridge), -7.87595 (downstream), +7.93668 (full). Mean absolute downstream log-odds change .0970; maximum .40463. The mean absolute factorial interaction is .16548, per-direction signed means ±.07673; **the grand signed interaction cancels algebraically** because reversing a pair exchanges the two hybrid states and negates the donor-relative margin. Do not interpret it as additive circuitry. Unrenormalized recipient, donor and other mass separate restoration from nonspecific disruption. Neutral p swap mostly moves mass outside the two cities; same-answer control preserves the recipient. The two directions are reciprocal interventions on the same pairs, not 32 independent data points.

Conclusion at this fixed slice: the explicitly supplied country token's residual state is sufficient to redirect the next-city token distribution almost as much as replacing every later residual state, whereas swapping the downstream states alone is insufficient in this setting. This is strong localization of the causal input signal **on these artificial bridge prompts**, not proof that the later states contain no information, that a head or dimension has been located, or that models infer the country internally during native composition. Since the source lies just three tokens before the answer position, it may be read directly at later layers. Need held-out source distance/carrier and other mappings before interpreting general propagation.

## Prior literature and distinction

- Jiahai Feng and Jacob Steinhardt, *How do Language Models Bind Entities in Context?*, arXiv:2310.17191v2, Appendix D.1 uses the person→country→capital task (and includes subject-specific output prefill); Appendix H and I/Table 4 discuss the extra factual recall burden versus direct relation retrieval. We adapt their task with Qwen native chat, exact one-token country bridge, neutral, wrong-bridge and format controls; this is not reproduction of their larger-model calibrated binding metric or evidence for the same binding-ID subspace.
- Ofir Press et al., *Measuring and Narrowing the Compositionality Gap in Language Models*, arXiv:2210.03350v3 / Findings EMNLP 2023 §2, Fig.1, §3.1 and Fig.6. They measure multi-hop failure conditioned on successful component questions and use self-ask to elicit intermediate answers. The conditional denominator and explicit bridge are established concepts. We inject a country (rather than having the model self-ask); exact counterfactual redirection plus neutral controls do not replicate their dataset or scaling claims.
- Sohee Yang et al., *Do Large Language Models Perform Latent Multi-Hop Reasoning without Exploiting Shortcuts?*, arXiv:2411.16679v2 §3, §5.1–5.2, §6.3. Their two-hop metric conditions on component competence and excludes guessable/corpus-cooccurring shortcuts. Our synthetic assignments reduce memorization of the specific person mapping but not all shortcuts; our panel has only four country pairs. No numerical comparison to Socrates.
- Eden Biran et al., *Hopping Too Late*, arXiv:2406.12775v2 §§2.2, 3–6, Figure 1. They use first-hop competent subsets and patchscopes/back-patching to locate endogenous bridge construction and propagation across larger models. Our artificial supplied bridge at a fixed midpoint tests which states carry influence after supplying it, not the endogenous first hop or their selected-layer rescue. No claim of novelty in the patching method or sequential reasoning mechanism.
- Stefan Heimersheim & Neel Nanda, *How to use and interpret activation patching*, arXiv:2404.15255v1 §§2.3–2.6, 3.2, 4.1. Reciprocal patch directions can differ; their AND/OR examples warn against inferring necessity from sufficiency. They discuss continuous logit differences alongside probability/readout metrics. Our exact single-token contrast plus same-answer/neutral controls and full-boundary identity are a narrow instrument test; we do not claim a minimal circuit or assert the patching result transfers to other prompt distributions.

## Replay

Requires Python 3.12, torch CPU 2.8.0, Transformers 4.57.1, NumPy 2.5.5 and SciPy 1.17.0. `2026-12-24_word_event/` contains the previous prerequisite code, configuration hash list and download script, not upstream weight bytes. From archive root:

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.1 numpy==2.5.5 scipy==1.17.0
bash 2026-12-24_word_event/FETCH_MODEL.sh
HF_HUB_OFFLINE=1 python bridge.py freeze
HF_HUB_OFFLINE=1 python bridge.py primary
HF_HUB_OFFLINE=1 python order_followup.py freeze
HF_HUB_OFFLINE=1 python order_followup.py run
HF_HUB_OFFLINE=1 python bridge.py assistant
HF_HUB_OFFLINE=1 python bridge.py words
HF_HUB_OFFLINE=1 python midpoint.py
python summarize_bridge.py
python summarize_order.py
python summarize_midpoint.py
```

Preregistration hashes recorded before each corresponding inference. Historical code reused and original archive SHA recorded; `gate.py` regenerates its 96-row frozen panel, which matches archived SHA. Artifact source dictionaries and complete raw outputs are supplied. No GitHub push.

### Completed semantic continuation replay

As preregistered, checked all four midpoint corners for every reciprocal direction, greedily predicting and recomputing the full sequence on each step with the selected residual slice overwritten only at original prompt positions. Newly generated positions are not overwritten. The first-step two-event probability replay agrees with the separately executed midpoint run within 2.47e-6. All 128 continuations terminated within eight tokens: identity 32/32 recipient, bridge-only 32/32 donor, downstream-only 32/32 recipient, full 32/32 donor. No ambiguous/missing answers. Thus the conclusion is not just a first-token segmentation effect. The full-transplant guarantee applies to the first step; after new tokens appear their lower-layer states are not patched, so this extra greedy check is empirical, not guaranteed by the initial identity.

Additional replay: `HF_HUB_OFFLINE=1 python midpoint_decode.py` (requires midpoint_results.json). See `MIDPOINT_DECODE_PRERUN_SHA256SUMS` and raw JSON. All 216 native/bridge/order, 64 word-start prompt-carriers and 32 directed factorial cases with 8 patch variants (plus clean donor endpoints), 128 patched greedy continuations completed. Approx. 42 minutes including restoration, design, actual inference and source checks (21:18–22:00 Beijing; packaging follows). Stop on decisive result rather than claiming a full hour. Next: freeze unseen countries/aliases, place the supplied bridge at greater distances and compare same-answer controls. Determine whether a fixed-layer source or downstream sufficiency survives held-out prompt changes. Only after native *unprefilled* two-hop competence passes attempt endogenous latent bridge interventions. Current 0.5B experiment says nothing about mechanism of a stronger model's multi-hop reasoning.
