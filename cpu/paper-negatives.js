const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  PageBreak, Footer, PageNumber
} = require('docx');
const fs = require('fs');

const MONO = 'Consolas';
const BODY = 'Georgia';

const p = (text, opts = {}) => new Paragraph({
  spacing: { after: opts.after ?? 120, line: 300 },
  alignment: opts.align ?? AlignmentType.JUSTIFIED,
  children: [new TextRun({
    text, font: opts.font ?? BODY, size: opts.size ?? 22,
    italics: opts.italic ?? false, bold: opts.bold ?? false,
  })],
});

const h1 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_1,
  spacing: { before: 360, after: 160 },
  children: [new TextRun({ text, font: BODY, size: 30, bold: true, color: '1a1a1a' })],
});

const h2 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_2,
  spacing: { before: 260, after: 120 },
  children: [new TextRun({ text, font: BODY, size: 25, bold: true, color: '2a2a2a' })],
});

const caption = (text) => new Paragraph({
  spacing: { before: 60, after: 200 },
  alignment: AlignmentType.LEFT,
  keepNext: true,
  children: [new TextRun({ text, font: BODY, size: 18, italics: true, color: '444444' })],
});

const code = (lines) => lines.map((l, i) => new Paragraph({
  spacing: { after: i === lines.length - 1 ? 160 : 0, line: 240 },
  children: [new TextRun({ text: l, font: MONO, size: 17 })],
}));

const W = 9026;

function table(headers, rows, widths) {
  const mkCell = (text, w, bold, align, keep) => new TableCell({
    width: { size: w, type: WidthType.DXA },
    shading: bold ? { type: ShadingType.CLEAR, fill: 'f0f0f0' } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: align ?? AlignmentType.LEFT,
      spacing: { after: 0, line: 240 },
      keepNext: !!keep,
      children: [new TextRun({ text, font: BODY, size: 18, bold: !!bold })],
    })],
  });
  const trs = [new TableRow({
    tableHeader: true, cantSplit: true,
    children: headers.map((hh, i) => mkCell(hh, widths[i], true,
      i === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT, true)),
  })];
  rows.forEach((r, ri) => {
    const keep = ri < rows.length - 1;
    trs.push(new TableRow({
      cantSplit: true,
      children: r.map((c, i) => mkCell(String(c), widths[i], false,
        i === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT, keep)),
    }));
  });
  return new Table({
    columnWidths: widths,
    width: { size: W, type: WidthType.DXA },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 4, color: '999999' },
      bottom: { style: BorderStyle.SINGLE, size: 4, color: '999999' },
      left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE },
      insideHorizontal: { style: BorderStyle.SINGLE, size: 2, color: 'dddddd' },
      insideVertical: { style: BorderStyle.NONE },
    },
    rows: trs,
  });
}

const children = [];

// title
children.push(new Paragraph({
  spacing: { before: 600, after: 80 },
  alignment: AlignmentType.CENTER,
  children: [new TextRun({
    text: 'Seven Things That Do Not Improve a Surrogate',
    font: BODY, size: 38, bold: true,
  })],
}));
children.push(new Paragraph({
  spacing: { after: 400 },
  alignment: AlignmentType.CENTER,
  children: [new TextRun({
    text: 'Negative results with mechanisms, from a kernel latency prediction study',
    font: BODY, size: 24, italics: true, color: '444444',
  })],
}));

// abstract
children.push(new Paragraph({
  spacing: { before: 200, after: 100 },
  alignment: AlignmentType.JUSTIFIED,
  children: [new TextRun({ text: 'Abstract', font: BODY, size: 22, bold: true })],
}));
children.push(p(
  'Negative results are rare in machine learning for systems, and rarer still with the mechanism ' +
  'attached. This paper reports six interventions that did not improve a kernel latency surrogate, ' +
  'plus a seventh result about the label budget itself, each with enough measurement to say why it ' +
  'failed and what that implies elsewhere.',
  { after: 100 }));
children.push(p(
  'The seven: a widely used acceptance metric that is not measurable; seven cache and SIMD features ' +
  'that are constant over the pool and whose predicted gain does not appear; weight-space repairs ' +
  'that fail even when given oracle knowledge of the residuals; six probabilistic selection rules ' +
  'that all lose to the point estimate; a per-group reliability gate that is 7.6 times worse on ' +
  'the tail than a global one; a ranking comparison whose null result was produced by a metric ' +
  'that could not represent the effect; and a labelling budget that fails bimodally rather than ' +
  'degrading gracefully.',
  { after: 100 }));
children.push(p(
  'Three of the seven turn out to be the same kind of error: a statistic that looks like a property ' +
  'of the system but is an artefact of how it was measured. A maximum over a small holdout, a hit ' +
  'rate quantised at 1/K, and a leave-one-out estimate on a model with as many parameters as ' +
  'points. We give the diagnostic that catches each, and argue that the habit of recomputing a ' +
  'statistic a second way is worth more than any single result here.',
  { after: 100 }));
children.push(p(
  'The paper closes with the one intervention that worked, which is not a model: for a group too ' +
  'small to identify, measure one cell, extract the mechanism, and refuse the model. Four timings ' +
  'settled whether a channel penalty is a dispatch cliff or a size-dependent effect, and ' +
  'simultaneously showed that no form identifiable from six points fits. A measurement can ' +
  'eliminate a hypothesis without supplying a replacement, and saying so is more useful than a ' +
  'model that fits six points and predicts nothing.',
  { after: 200 }));

// 1
children.push(h1('1  Why report negatives'));
children.push(p(
  'The published record in systems machine learning is a record of successes. A feature that ' +
  'improves a cost model by four per cent is published; a feature that was predicted to improve it ' +
  'by forty per cent and does not is not. The consequence is that every practitioner re-derives ' +
  'the same failures, and the field\'s prior over what works is biased upward by an unknown amount.'));
children.push(p(
  'This paper is a small correction. It reports seven negative results on a single surrogate model, ' +
  'each implemented, measured, and explained. The model itself — a Gaussian process over analytical ' +
  'shape features predicting XNNPACK kernel latency on ARM64 — reaches 1.46% median relative error, ' +
  'which is good enough that the failures are interesting rather than symptoms of a broken setup.'));
children.push(p(
  'Each section follows the same shape: what we expected, what we did, what happened, and the ' +
  'mechanism. We report the mechanism because a bare negative is not reusable — knowing that cache ' +
  'features failed tells you nothing about whether they will fail in your setting, while knowing ' +
  'that they were constant over the pool because working sets never exceeded L2 tells you exactly ' +
  'when to check.'));
children.push(p(
  'The setting: 513 candidates spanning convolution (five implementations), matmul, pooling and ' +
  'reduction, each measured five times on an 8-core ARM64 device, labels being the median across ' +
  'sessions. Features are 68 analytical quantities computed from the candidate descriptor — no ' +
  'measurement, no hardware counter.'));

// 2 the invalid metric
children.push(h1('2  A maximum over a holdout is not a measurable criterion'));
children.push(p(
  'The project began with an acceptance criterion of maximum relative error on slow candidates ' +
  'below 40%. It is the natural thing to ask for: "predicted 100 microseconds, actual between 60 ' +
  'and 140" is how a systems engineer would state the requirement.'));
children.push(p(
  'It is not measurable. A maximum over a holdout scales with the size of that holdout: the same ' +
  'model scores 6% at n=20 and 77% at n=154 — a thirteenfold change produced entirely by how many ' +
  'points you chose to evaluate on.'));
children.push(caption(
  'Table 1. The same model, evaluated under the maximum criterion at different holdout sizes.'));
children.push(table(
  ['Holdout n', 'MRE_slow', 'p95', 'Band40'],
  [
    ['20', '6%', '5.89%', '100.0%'],
    ['50', '10%', '6.85%', '100.0%'],
    ['100', '23%', '7.66%', '99.0%'],
    ['154', '77%', '9.06%', '98.7%'],
  ], [2600, 2000, 2200, 2226]));
children.push(p(
  'The maximum grows thirteenfold across that range; the 95th percentile grows by half and band40 ' +
  'by one point. Band40 has a coefficient of variation of 0.02 across splits against 0.90 for the ' +
  'maximum, which is the property that makes it usable as a criterion.'));
children.push(p(
  'An earlier model on a smaller pool showed the same effect with different numbers — 63% at n=20 ' +
  'to 156% at n=100 — which is itself the point: the absolute value of this statistic is a joint ' +
  'property of the model, the pool and the evaluation size, so two numbers computed under it are ' +
  'comparable only if all three match.'));
children.push(p(
  'We also note what the criterion did to the research programme. Because the maximum is ' +
  'dominated by evaluation noise, every result computed under it was incomparable with every ' +
  'other, and a model that had in fact reached 1.46% median error was reported for some time as ' +
  'failing its acceptance bar. The metric was the problem, not the model.'));

// 3 cache features
children.push(h1('3  Cache and SIMD features, constant over the pool'));
children.push(p(
  'Seven analytical features were designed to capture memory-hierarchy effects: occupancy, ' +
  'prefetch distance, vector utilisation, bank conflicts, and three others derived from the ' +
  'machine profile and the working-set size. The predicted gain was 30-40% relative on p90.'));
children.push(p(
  'Five of the seven are constant across the entire pool, because working sets never exceed L2 and ' +
  'the remaining two never bind. A constant feature carries no information; the model with all ' +
  'seven performs identically to the model without them, to the digit.'));
children.push(p(
  'The two that do vary deliver a few percentage points with a sign that depends on the ' +
  'evaluation protocol: worse in 82% of holdout splits, marginally better in pooled 5-fold. That ' +
  'is what a noise feature looks like.'));
children.push(p(
  'What makes this worth reporting is the replication. An independent 441-candidate label set from ' +
  'a different microarchitecture, produced by a different measurement method, shows the same null ' +
  'result — including inside im2col, the operator class the mechanism was specifically designed to ' +
  'fix. The features were a plausible hypothesis, tested properly, and refuted twice.'));
children.push(p(
  'The mechanism, and the reason to check before you build them: on a pool where the largest ' +
  'working set is under L2 capacity, there is no cache hierarchy to model. Compute your pool\'s ' +
  'working-set distribution before designing occupancy features; if the maximum is below your L2 ' +
  'size, they will be constant.'));

// 4 WSP
children.push(h1('4  Weight-space repair fails with oracle information'));
children.push(p(
  'Weight-space programming edits a fitted model\'s weights directly rather than retraining. It is ' +
  'an appealing idea for a surrogate, because you know what you want to fix: the model is biased ' +
  'low on one operator class, so edit the weights that produce that bias.'));
children.push(p(
  'We tested five repairs: direction removal (project out the offending weight direction), a ' +
  'shortcut circuit (route around the failing layer), a roofline prior (inject an analytical term), ' +
  'per-operator weight edits, and an oracle shift that corrects each operator by its true holdout ' +
  'residual.'));
children.push(p(
  'All five fail. The oracle shift is the interesting one, because it is the ceiling: it knows ' +
  'exactly how wrong each operator is, and it still moves the maximum error only from 122% to 97% ' +
  'while leaving one of fifteen runs under 20%.'));
children.push(p(
  'The mechanism is that the errors are not a level offset. If the model were biased high on ' +
  'conv2d by a consistent amount, an oracle shift would fix it completely. It does not, because ' +
  'the error within an operator class varies candidate by candidate — some are 20% high, some 40% ' +
  'low — so any edit that moves the group moves its members in the same direction and fixes ' +
  'nothing.'));
children.push(p(
  'The reading half of weight-space programming does work, and it is how the one successful ' +
  'feature change was found: inspecting fitted coefficients revealed a large term on the number of ' +
  'Python calls a candidate makes, which became an explicit feature and improved held-out error. ' +
  'Reading scales down; repair does not.'));

// 5 probabilistic selection
children.push(h1('5  Probabilistic selection does not beat the point estimate'));
children.push(p(
  'A Gaussian process returns a distribution, so selecting on it rather than on the mean is the ' +
  'obvious refinement: pick the candidates most likely to be in the true top-K, or select on a ' +
  'pessimistic quantile to avoid disasters.'));
children.push(p(
  'We tried six rules with paired Nadeau-Bengio intervals on 20 splits: the sampled probability ' +
  'of membership, the objective-matched expected time, and shifts by -0.5, -1, +1 and +2 standard ' +
  'deviations.'));
children.push(caption('Table 2. Selection rules on the floor-excluded pool, K=20.'));
children.push(table(
  ['Rule', 'Median regret', 'vs mean', 'N-B 95% CI'],
  [
    ['mean (baseline)', '0.72%', '—', '—'],
    ['expected time, exp(mu + s2/2)', '0.87%', '+0.11pp', '±0.48'],
    ['mean + 1 sd', '1.12%', '+0.69pp', '±2.05'],
    ['mean + 2 sd', '1.20%', '+1.22pp', '±2.45'],
    ['mean - 1 sd', '2.02%', '+30.35pp', '±115.72'],
  ], [3600, 2200, 1600, 1626]));
children.push(p(
  'No rule beats the mean. The reason is measurable and is the most transferable result in this ' +
  'paper: the predictive standard deviation correlates +0.349 with the magnitude of the error and ' +
  '-0.011 with its direction.'));
children.push(p(
  'It tells you how wrong the model is likely to be. It tells you nothing about which way. Any ' +
  'shift by a multiple of it therefore reorders candidates using a quantity that carries no ' +
  'information about the ordering, and the resulting ranking is noise with extra steps.'));
children.push(p(
  'This is not a defect of the Gaussian process. Predictive uncertainty from any distance-based ' +
  'model is a function of how far the candidate sits from the training data, and distance is ' +
  'symmetric — a point far from all training data is uncertain whether its true value is above or ' +
  'below the local mean. A measure that encoded direction would have to come from the residuals\' ' +
  'signs, which a symmetric prior cannot supply.'));
children.push(p(
  'The practical consequence cuts both ways. Uncertainty is a valid guard: gating on it covers ' +
  '97% of the pool at a 30% worst case. It is an invalid selector. These are not two uses of the ' +
  'same calibrated quantity, and no amount of recalibration separates them.'));

// 6 per-group gate
children.push(h1('6  A per-group reliability gate is worse than a global one'));
children.push(p(
  'Operator groups differ in how uncertain the model is, so calibrating the reliability threshold ' +
  'per group seems obviously better than one global threshold.'));
children.push(p(
  'It is 7.6 times worse on the tail: 185% worst case against 24.2%. The reason is that a ' +
  'coverage target per group is the wrong objective. It forces acceptance of 97% of the reduction ' +
  'group, whose predictions are wrong by a median of 105%. The global threshold rejects all of ' +
  'them because every reduction candidate has predictive sd above 0.20, which is exactly right.'));
children.push(caption(
  'Table 3. Predictive sd by group. The ordering is monotone in error, which is what makes a ' +
  'single threshold work.'));
children.push(table(
  ['Group', 'n', 'sd p50', 'sd p90', 'Error p50'],
  [
    ['conv', '464', '0.025', '0.037', '1.29%'],
    ['matmul', '27', '0.052', '0.091', '1.80%'],
    ['pool', '16', '0.102', '0.290', '6.16%'],
    ['reduce', '6', '0.593', '1.488', '104.74%'],
  ], [2400, 1200, 1800, 1800, 1826]));
children.push(p(
  'A gate\'s job is to accept only what the model can support. It is not to accept a fixed fraction ' +
  'of each group. Fixing the acceptance rate per group is a coverage constraint imposed where ' +
  'coverage is not the objective.'));

// 7 the quantisation null
children.push(h1('7  A null result produced by the metric'));
children.push(p(
  'This is the failure mode most worth generalising, because it produced a wrong conclusion that ' +
  'survived three separate tests.'));
children.push(p(
  'The Gaussian process is five times more accurate than a gradient-boosted tree on this pool. It ' +
  'should therefore rank better. Three independent tests — two split generators, a candidate-level ' +
  'McNemar test, and a floor-excluded comparison — all reported no significant difference in top-K ' +
  'quality.'));
children.push(p(
  'The metric was a hit rate: the fraction of the true top-K recovered. At K=20 that statistic ' +
  'takes 20 values, so it moves in 5 percentage-point steps. A model that swaps one fewer ' +
  'candidate per split changes it by exactly one step, which is inside the noise of a 30-split ' +
  'estimate. The metric cannot represent the effect it is being asked to detect.'));
children.push(p(
  'Swap counts are not quantised. Paired over 40 splits:'));
children.push(caption('Table 4. Swap counts, the unquantised ranking statistic.'));
children.push(table(
  ['K', 'GBM swaps', 'GP swaps', 'Saved', 'Reduction', 'N-B 95% CI', 'Verdict'],
  [
    ['10', '1.90', '1.30', '+0.60', '32%', '±1.15', 'no difference'],
    ['20', '1.77', '1.10', '+0.68', '38%', '±1.21', 'no difference'],
    ['50', '3.05', '1.20', '+1.85', '61%', '±1.45', 'GP better'],
    ['100', '2.25', '0.80', '+1.45', '64%', '±1.52', 'no difference'],
  ], [700, 1500, 1400, 1200, 1400, 1400, 1426]));
children.push(p(
  'The better model makes 32 to 64 per cent fewer swaps at every K, and at K=50 the difference ' +
  'clears its interval. The effect was present throughout; at K=20 it surfaced as a 3.4 ' +
  'percentage-point hit-rate difference, smaller than the step the metric can express.'));
children.push(p(
  'The lesson: a null result on a coarse statistic is not evidence of no effect. Before concluding ' +
  'that two models rank equally, check whether the metric can represent the difference at all. ' +
  'Here it could not, by construction.'));

// 8 the bimodal budget
children.push(h1('8  A small labelling budget fails bimodally, not gradually'));
children.push(p(
  'A surrogate saves measurement effort only if it can work from few labels. The natural ' +
  'assumption is graceful degradation: fewer labels, somewhat worse shortlist, and a practitioner ' +
  'trades cost against quality along a curve.'));
children.push(p(
  'On this pool it does not degrade. It fails in one of two ways.'));
children.push(caption(
  'Table 5. Surrogate-guided shortlist against exhaustive search, 20 trials per budget.'));
children.push(table(
  ['Label budget', 'Benchmarks', 'vs exhaustive', 'Median regret', 'Reached optimum'],
  [
    ['20', '40', '-92%', '55% or 300%', '40%'],
    ['40', '60', '-87%', '27.5%', '50%'],
    ['100', '120', '-71%', '0.0%', '95%'],
    ['200', '220', '-30%', '0.0%', '85%'],
  ], [1800, 1700, 1800, 2000, 1726]));
children.push(p(
  'At twenty labels the regret takes one of two values — about 55%, or about 300% — with nothing ' +
  'in between. Twenty labels either place the model in the right region of the pool or in the ' +
  'wrong one entirely; there is no partial success to interpolate.'));
children.push(caption(
  'Table 6. The same budget evaluated with different seed counts. The median moves fivefold.'));
children.push(table(
  ['Seeds', 'k=20 median', 'k=20 p90', 'k=100 median', 'k=100 p90'],
  [
    ['10', '299.88%', '299.88%', '0.00%', '0.00%'],
    ['20', '54.97%', '299.88%', '0.00%', '0.00%'],
    ['40', '54.97%', '299.88%', '0.00%', '54.97%'],
  ], [1400, 2000, 2000, 2000, 1626]));
children.push(p(
  'So a small budget is not a trade-off between cost and quality. It is a coin flip, and half the ' +
  'flips are unusable. A practitioner who benchmarks 40 candidates instead of 413 has a 40% chance ' +
  'of getting the right answer and a 60% chance of being wrong by more than half.'));
children.push(p(
  'We found this because an automated audit recomputed the row with a different seed count and ' +
  'failed the claim. Both numbers were right. That is the useful part: a statistic whose median ' +
  'moves fivefold with the seed count cannot be pinned to a value, and reporting "55% regret" ' +
  'would have described one mode of a two-mode distribution as if it were the whole.'));
children.push(p(
  'The lesson generalises beyond this pool. Before reporting a budget-versus-quality curve, check ' +
  'whether the quality axis is unimodal. If it is not, the curve is a story about sampling, not ' +
  'about the method.'));

// 8 what they have in common
children.push(h1('9  Three of the six are measurement artefacts'));
children.push(p(
  'The invalid metric, the quantised hit rate, and — from the companion paper — a leave-one-out ' +
  'estimate on a model with as many parameters as points are all the same kind of error. A ' +
  'statistic that looks like a property of the system is in fact a property of how it was ' +
  'measured.'));
children.push(p(
  'In each case the diagnostic is the same: recompute the statistic a second way and check the two ' +
  'agree.'));
children.push(caption('Table 7. Three artefacts and the recomputation that exposes each.'));
children.push(table(
  ['Artefact', 'Looks like', 'Recomputation that exposes it'],
  [
    ['maximum over holdout', 'a strict accuracy bar', 'vary the holdout size'],
    ['hit rate at K=20', 'no ranking difference', 'count swaps instead'],
    ['leave-one-out at n=p+1', 'a model that generalises', 'shrink the training fold'],
  ], [2600, 2800, 3626]));
children.push(p(
  'This is not a deep insight, but it is an easily forgotten one, and each of the three cost real ' +
  'time here. The habit that catches them is cheap: for any headline statistic, compute the ' +
  'version that cannot be gamed by the artefact and see whether the conclusion survives.'));

// 9 the one that worked
children.push(h1('10  The intervention that worked was a measurement'));
children.push(p(
  'One group resisted every model: six reduction candidates spanning three orders of magnitude. ' +
  'Seven model forms were tried — log-linear, power law, bilinear with and without regularisation, ' +
  'work-plus-indicator, per-group structured, and a hybrid — and the best left 52% median error at ' +
  'a realistic fold size.'));
children.push(p(
  'Rather than try an eighth form, we measured. A two-by-two factorial in (element count, channel ' +
  'count) needed four cells; three already existed in the label set, so one timing completed it.'));
children.push(caption(
  'Table 8. The completed factorial. The channel penalty nearly doubles when N quadruples.'));
children.push(table(
  ['Cell', 'Latency', 'Penalty'],
  [
    ['N=4096, C=1', '2.08us', '—'],
    ['N=4096, C=4', '9.85us', '4.74x'],
    ['N=16384, C=1', '4.231us', '—'],
    ['N=16384, C=4', '35.08us', '8.29x'],
  ], [3000, 3000, 3026]));
children.push(p(
  'That one number settled the mechanism: the penalty grows with size, so it is an exponent shift ' +
  'and not a dispatch cliff, which would hold it constant. And it simultaneously refused the ' +
  'model: refitting two parameters at the measured exponent gives 111.8% median error against the ' +
  'plain model\'s 104.7%, worse than doing nothing.'));
children.push(p(
  'The two estimates of that exponent also disagree by a factor of two — 0.199 from fitting the ' +
  'six points, 0.404 from the factorial. If the model form were right, both would agree within ' +
  'noise. So the form fits better than its competitors and its parameters are still not ' +
  'identified. A model can be the best of a bad set and still be wrong.'));
children.push(p(
  'The conclusion is to measure those six candidates. Four timings bought a mechanism and ruled ' +
  'out a modelling approach; they did not buy a predictor. A measurement can eliminate a hypothesis ' +
  'without supplying a replacement, and reporting that plainly is more useful than a model that ' +
  'fits six points and predicts nothing.'));

// 10 conclusion
children.push(h1('11  Conclusion'));
children.push(p(
  'Six interventions did not improve a kernel latency surrogate, and a seventh showed that the ' +
  'label budget itself fails bimodally rather than degrading gracefully. Three of the six failed for the same ' +
  'reason — a statistic that measured the evaluation rather than the system — and the diagnostic ' +
  'that catches all three is to recompute the statistic a second way.'));
children.push(p(
  'The other three failed for reasons specific to their mechanism: features that are constant over ' +
  'the pool because the working sets never reach the cache level they describe; repairs that move ' +
  'a group without fixing a member, because the errors are not a level offset; and a coverage ' +
  'target applied where coverage is not the objective.'));
children.push(p(
  'The intervention that did work was not a model. For a group too small to identify, measure one ' +
  'cell, extract the mechanism, and refuse the model. That is the generalisable finding, and it is ' +
  'the opposite of the instinct the rest of the field rewards.'));

// references
children.push(h1('References'));
[
  'Nadeau, C., Bengio, Y. "Inference for the Generalization Error." Machine Learning, 52, 2003.',
  'Angelopoulos, A., Bates, S. "Conformal Prediction: A Gentle Introduction." Foundations and ' +
  'Trends in Machine Learning, 16(4), 2023.',
  'Chow, C. "On Optimum Recognition Error and Reject Tradeoff." IEEE Transactions on Information ' +
  'Theory, 16(1), 1970.',
  'Zheng, L., et al. "Ansor: Generating High-Performance Tensor Programs for Deep Learning." ' +
  'OSDI, 2020.',
  'Williams, S., Waterman, A., Patterson, D. "Roofline: An Insightful Visual Performance Model ' +
  'for Multicore Architectures." Communications of the ACM, 52(4), 2009.',
  'XNNPACK: a library of optimized neural network operators for ARM and x86. Google, open source.',
].forEach((r) => children.push(p(r, { after: 80 })));

children.push(h1('Appendix  Reproducing these negatives'));
children.push(p(
  'Every number is recomputed from the repository by an audit of 371 gated claims, each compared ' +
  'against the value quoted here with a tolerance set at the statistic\'s run-to-run spread. The ' +
  'test suite has 213 tests (196 passing, 17 skipped). The intended first action for a reader is:'));
children.push(...code([
  'python3 verify_claims.py     # 371/371 claims verified',
  'python3 -m pytest tests      # 196 passed, 17 skipped (213 collected)',
]));
children.push(p(
  'The audit has caught six errors in this project, including three figures in a summary section ' +
  'that had drifted from the values they summarised. It is not an independent verification — it ' +
  'was written by the same author — but it is the reason the numbers here can be trusted to the ' +
  'precision quoted.'));

const doc = new Document({
  styles: { default: { document: { run: { font: BODY, size: 22 } } } },
  sections: [{
    properties: { page: { margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({
            children: [PageNumber.CURRENT], font: BODY, size: 18, color: '666666',
          })],
        })],
      }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync('paper-negatives.docx', buf);
  console.log('wrote paper-negatives.docx', buf.length, 'bytes');
});
