# CISSP Study Plan — Sprint to Exam
*Last updated: July 21, 2026*

Supersedes the Nov 2025 3-month plan PDF and the Jan 29 session package (both removed — dates and progress numbers in them are stale). This is now the single living plan doc for this repo. Update it as weeks complete instead of creating new files.

---

## 1. Context

- Software engineer, full-time FTE. CISSP is one step in a 2-year, $200K USD income career plan — needs to be done in time to move on to the next certification/material.
- Prefers direct, no-fluff analysis and realistic probability assessments over motivational framing. Metric units.
- Studying since November 2025. Took a 2+ month break due to life phases; resuming now.
- Mornings are protected for other businesses, not available for CISSP study.

## 2. Status as of July 21, 2026

**Done:** Domains 1–6, and substantially through Domain 7 (Security Operations) via Mike Chapple's LinkedIn Learning course (last ~10% remaining).

**Not started:** Domain 8 — Software Development Security (Sybex ch. 20–21, smallest domain at 11% exam weight).

**Not yet done:** No practice tests taken, no dedicated question bank purchased/activated yet. This is the biggest unknown going into the sprint — see §5.

## 3. The hard constraint

On-call starts the week of **Monday, Aug 24, 2026**, minimum 3 weeks. Want the exam done before then.

That gives a window of **Jul 21 → Aug 23 (31 days)**, and it shouldn't be used down to the wire — sitting the exam the same weekend on-call starts is a bad idea regardless of prep. Target exam date: **Friday, Aug 21, 2026**, leaving Sat/Sun as pure rest before on-call.

If you haven't booked yet: book it now for Aug 21. Slots can be limited, and rescheduling ahead of time (check ISC2/Pearson VUE's current notice window and fee when you book) is far cheaper than an unprepared attempt plus a 30-day lockout that lands you inside on-call anyway.

## 4. Weekly time budget

| Block | Time | Use |
|---|---|---|
| Weekday lunch | 45 min × 5 = 3.75 hr/wk | Practice questions, immediate review of wrong answers |
| Weekday evening | 45 min × 5 = 3.75 hr/wk | Content review, flashcards, weak-domain remediation |
| Weekend | 6 hr/wk total | Full timed practice exams + review, deep domain work |
| Commute | ~30 min/day, audio only | Finish LinkedIn course, then audio review (Pete Zerger, Kelly Handerhan, Luke Ahmed) |
| Mornings | — | Off-limits — protected for other business work |

**~13.5 focused hours/week + ~2.5 audio hours/week ≈ 16 hr/week, ~72 hours total over the sprint.**

Runs are currently feed-scrolling time, not study time — leaving that alone. If a week falls behind, swapping a run or two to audio content is the one lever in reserve; don't build it into the baseline plan.

## 5. Resources — use what's already paid for

- **Sybex/Wiley online test bank** (bundled with the Official Study Guide you already own) — activate this **today** if you haven't. This is the primary practice-question engine. No need to buy Boson ExSim-Max or LearnZapp given the time and cost tradeoff — the Sybex bank plus chapter-end questions is enough volume if used properly (understand *why* wrong answers are wrong, don't just grind for a score).
- Finish Mike Chapple's LinkedIn Learning course (commute time, week 0).
- Free audio/video reinforcement, used for commute/passive review, not primary learning: Pete Zerger Exam Cram, Kelly Handerhan "Why You Will Pass the CISSP," Luke Ahmed "Think Like a Manager."
- `cissp_10th_ed_domain_chapter_map.md` in this repo — domain-to-chapter reference, still accurate for the 10th edition.

## 6. Week-by-week

### Week 0 — Jul 21 (Tue) – Jul 26 (Sun): Diagnose, don't guess
- **Today/tomorrow:** activate Sybex test bank access. Book the Aug 21 exam slot.
- Finish the last 10% of the LinkedIn course (commute).
- Lunch/evening blocks: close out Domain 7 (chapters 16–19) — notes + flashcards on anything shaky.
- Start Domain 8 reading (chapters 20–21) in remaining lunch/evening slots.
- **Weekend (6 hrs): take one full-length timed practice exam cold**, from the Sybex bank, covering everything except Domain 8 material you haven't read yet. Score it by domain. This is the real baseline — it will tell us if 2 months off did more damage than it feels like, and expected that Domain 8 drags the score down (that's fine, not yet studied).

### Week 1 — Jul 27 – Aug 2: Close Domain 8, start practice rotation
- Finish Domain 8 chapters + chapter-end questions.
- Daily lunch practice questions, weighted toward whatever the Week 0 diagnostic flagged as weakest.
- Evenings: remediation on weak topics from the diagnostic (not fresh material).
- Weekend: second full timed practice exam (now covering all 8 domains) + thorough review of every wrong answer.

### Week 2 — Aug 3 – Aug 9: **GO/NO-GO CHECKPOINT (Mon Aug 3)**
Look at the Week 0 and Week 1 practice scores honestly:
- **Trending ≥60–65% and climbing** → green light, keep Aug 21.
- **Flat or below that** → don't force it. Move the exam to right after the on-call block ends rather than sit it underprepared — reschedule this week while there's still notice, not the week before.
- Rest of week: heavy daily question volume, weak-domain drilling, start memorization items (ports, crypto algorithms/key sizes, security models — Bell-LaPadula/Biba/Clark-Wilson, BCP/DR metrics — RTO/RPO/MTD/MTBF/MTTR).
- Weekend: third full timed exam, target 65–70%+.

### Week 3 — Aug 10 – Aug 16: Full-spectrum simulation
- Continue daily practice volume, cross-domain integration focus (questions that blend domains, which is how the real exam behaves).
- Weekend: fourth timed exam + one shorter focused test on remaining weak spots. Target 70–75%+ consistency.

### Week 4 — Aug 17 – Aug 21: Taper + exam
- **Mon–Tue (17–18):** light review only, 45 min max, own notes and memorization items — no new content.
- **Wed (19):** 30 min light review. Confirm logistics: two forms of ID (one government photo ID), confirmation details, testing center location/route.
- **Thu (20):** no studying. Rest, light exercise, sleep early.
- **Fri (21): EXAM DAY.** Arrive 30 min early, eat a proper breakfast, trust the prep.
- Sat–Sun (22–23): pure rest before on-call starts Monday.

## 7. Exam mindset (carried forward — still holds)

- Think like a manager/CISO, not a technician: *"implement encryption appropriate to data classification"* beats *"use AES-256."*
- Priority order: People → Process → Technology.
- Choose the answer addressing root cause/business risk, not the most technical fix.
- Read all four options before choosing; eliminate the obviously wrong ones; pick the **most comprehensive** answer, not just a correct one.
- CAT exam: 125–175 questions, up to 4 hours, can't go back to previous questions. Going past 125 isn't automatically bad news — the system is still determining competency.

## 8. Open items

- [ ] Activate Sybex/Wiley test bank
- [ ] Book Aug 21 exam
- [ ] Week 0 diagnostic score, by domain
- [ ] Week 3 checkpoint decision logged here (go / reschedule)
