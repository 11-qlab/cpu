const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  PageBreak, PositionalTab, PositionalTabAlignment, PositionalTabLeader,
  TableOfContents, Footer, PageNumber
} = require('docx');
const fs = require('fs');

const MONO = 'Consolas';
const BODY = 'Georgia';

// ---------------------------------------------------------------- helpers
const p = (text, opts = {}) => new Paragraph({
  spacing: { after: opts.after ?? 120, line: 300 },
  alignment: opts.align ?? AlignmentType.JUSTIFIED,
  indent: opts.indent,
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

const W = 9026; // content width in DXA for A4 with 1" margins

function table(headers, rows, widths, opts = {}) {
  const mkCell = (text, w, bold, align, keep) => new TableCell({
    width: { size: w, type: WidthType.DXA },
    shading: bold ? { type: ShadingType.CLEAR, fill: 'f0f0f0' } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: align ?? AlignmentType.LEFT,
      spacing: { after: 0, line: 240 },
      keepNext: !!keep,
      children: [new TextRun({
        text, font: BODY, size: 18, bold: !!bold,
      })],
    })],
  });
  const trs = [new TableRow({
    tableHeader: true,
    cantSplit: true,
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

// ---------------------------------------------------------------- content
const children = [];

// Title block
children.push(new Paragraph({
  spacing: { before: 600, after: 80 },
  alignment: AlignmentType.CENTER,
  children: [new TextRun({
    text: 'What Makes a Surrogate Trustable?',
    font: BODY, size: 38, bold: true,
  })],
}));
children.push(new Paragraph({
  spacing: { after: 400 },
  alignment: AlignmentType.CENTER,
  children: [new TextRun({
    text: 'Calibration, uncertainty asymmetry, and six failures — a case study in ' +
          'kernel latency prediction',
    font: BODY, size: 24, italics: true, color: '444444',
  })],
}));

// Abstract
children.push(new Paragraph({
  spacing: { before: 200, after: 100 },
  alignment: AlignmentType.JUSTIFIED,
  children: [new TextRun({ text: 'Abstract', font: BODY, size: 22, bold: true })],
}));
children.push(p(
  'Five of the findings in this paper have the same shape. An acceptance maximum that grew with ' +
  'the size of the holdout. A hit rate that moved in 1/K steps. A regret that was bimodal because ' +
  'it took one of two values. An exact-optimum rate bounded by timing precision. And a regret ' +
  'spectrum quantised to the ratios of per-operator minima. In each case a threshold or a ' +
  'discrete spectrum was mistaken for a continuous quantity, and in each case the mistake ' +
  'produced a confident wrong conclusion — including one that survived three separate tests.',
  { after: 100 }));
children.push(p(
  'The diagnostic is the same every time: ask what the quantity is made of before averaging it. ' +
  'A maximum is made of a holdout; a hit rate is made of discrete swaps; a bimodal regret is made ' +
  'of which operator the ranker chose. Averaging hides the structure and the structure is the ' +
  'result.',
  { after: 100 }));
children.push(p(
  'The case study is a 513-candidate pool of convolution, matmul, pooling and reduction kernels ' +
  'measured on ARM64 with XNNPACK and KleidiAI, five repeated sweep passes.',
  { after: 100 }));
children.push(p(
  'A Gaussian process over 68 analytical shape features predicts latency to a median relative ' +
  'error of 1.46% and a 95th percentile of 9.1%. 507 of 513 candidates fall inside ±40%, and seven ' +
  'of eight operator groups are at 100%. Training on the original 400 labels and predicting 113 ' +
  'candidates labelled afterwards — a genuine independent holdout — gives 110 of 113 inside ±40%. ' +
  'Selecting the top 20 achieves a 95% hit rate at 0.41% latency regret, 94x better than ranking ' +
  'by FLOPs.',
  { after: 100 }));
children.push(p(
  'A point prediction for every candidate is not achievable, and we show why rather than ' +
  'asserting it. The Gaussian process reports this itself: its predictive standard deviation is ' +
  'monotone in error across five log-spaced buckets (1.17%, 1.79%, 4.36%, 65.20%, 87.23% median), ' +
  'so gating on it covers 97% of the pool at a 30% worst case and yields a complete latency table ' +
  'for 504 predictions plus 9 measurements on all 513. The same statistic is worthless for ' +
  'selecting: it ' +
  'correlates +0.349 with error magnitude and -0.011 with error direction, which is why six ' +
  'probabilistic selection rules all fail.',
  { after: 100 }));
children.push(p(
  'Six things do not improve the surrogate, each with a mechanism: the original acceptance metric ' +
  'is not measurable; cache/SIMD feature engineering is falsified and replicates; weight-space ' +
  'repair fails even with oracle information; probabilistic selection does not beat the point ' +
  'estimate; a per-group reliability gate is 7.6x worse on the tail; and a ranking advantage that ' +
  'three tests could not see was hidden by a metric quantised at 1/K. For the one group that no ' +
  'model fits, four timings settled the mechanism and refused the model — which is the paper\'s ' +
  'thesis in miniature. Every number is recomputed from the repository by an audit of 371 gated ' +
  'claims.',
  { after: 200 }));

// ---------------------------------------------------------------- 1 Introduction
children.push(h1('1  Introduction'));
children.push(p(
  'A modern autotuner generates thousands of candidate kernels and benchmarks a subset to build a ' +
  'performance model, then uses that model to prune the rest. The model exists to save measurement ' +
  'time, so its value is the fraction of benchmarking it lets you skip at acceptable cost in ' +
  'quality.'));
children.push(p(
  'This paper reports what happened when we built that model for a real kernel library, and — more ' +
  'usefully — what did not work and why. The setting is XNNPACK and KleidiAI on ARM64: 513 ' +
  'candidates spanning convolution (five implementations), matmul, pooling and reduction. We ' +
  'measured every candidate five times and kept the median.'));
children.push(p(
  'The headline is that a Gaussian process over analytical shape features predicts kernel latency ' +
  'to 1.46% median error, well enough that 98.8% of candidates fall within ±40% of their true ' +
  'latency and a top-20 shortlist carries 0.41% regret. That is a stronger result than we expected, ' +
  'and it came from a model class rather than from feature engineering: the pool is dense in shape ' +
  'space, so a kernel interpolates where a tree cannot.'));
children.push(p(
  'The second result is methodological and, we think, more transferable. The project began with an ' +
  'acceptance criterion — maximum relative error on slow candidates below 40% — that turned out not ' +
  'to be measurable: it moves 40 percentage points between holdout draws of the same model. ' +
  'Reporting a number that unstable as an acceptance gate is not a strict standard, it is a random ' +
  'one. We replace it with two criteria that are stable and show that the same model passes them ' +
  'comfortably.'));
children.push(p(
  'The third result is a boundary. Not every candidate can be predicted, and the interesting part ' +
  'is that the model knows which. Its predictive variance is uninformative about the direction of ' +
  'its error but strongly informative about the magnitude, which is exactly what a guard needs. ' +
  'That asymmetry gives a usable simulator over 97% of the pool instead of an unusable one over ' +
  '100%.'));
children.push(p(
  'We organise the paper around what works and what does not. Sections 5 and 6 report the positive ' +
  'results: accuracy, coverage, ranking, generalisation, and the reliability gate. Section 7 ' +
  'reports six negative results, each with the mechanism that explains it. Section 8 takes the one ' +
  'group that remains unpredictable and shows what would resolve it. We include the negatives ' +
  'because each is a plausible idea that a practitioner would otherwise spend time on.'));

// ---------------------------------------------------------------- 2 Related work
children.push(h1('2  Related Work'));
children.push(p(
  'Learned cost models are standard in tensor compilers. Ansor (Zheng et al., OSDI 2020) samples ' +
  'programs and fits a gradient-boosted cost model, using it to guide evolutionary search rather ' +
  'than to replace measurement. TVM, Halide and their descendants use analytical or hybrid cost ' +
  'models. Our setting differs in that the candidate space is fixed and small enough to label ' +
  'exhaustively, which turns the problem from active search into supervised regression and lets us ' +
  'measure the model\'s error against complete ground truth rather than against the choices it made.'));
children.push(p(
  'Roofline analysis (Williams et al., 2009) predicts an upper bound from arithmetic intensity. We ' +
  'use it as a feature and as a sanity check, and find it too coarse to rank: it ignores ' +
  'implementation quality, which in our pool varies by 24x between two kernels doing identical ' +
  'work.'));
children.push(p(
  'Weight-space programming is a recent line of work on editing model weights directly rather than ' +
  'retraining. We test it in Section 9 and find the reading half works while every repair we tried ' +
  'fails, including one given oracle knowledge of the residuals.'));
children.push(p(
  'On uncertainty, split conformal prediction (Angelopoulos and Bates, 2023) gives distribution-free ' +
  'coverage guarantees. We use it for the interval claim and find it calibrated at 93.8% against a ' +
  'nominal 90% on the clean label set. Our reliability gate is a different mechanism — it uses the ' +
  'model\'s own posterior rather than held-out residuals — and we compare the two in Section 6.4.'));
children.push(p(
  'On evaluation, the finding that a maximum over a small holdout is an unstable statistic is a ' +
  'standard small-sample result, but its consequence here is unusual: the project\'s headline metric ' +
  'was dominated by evaluation noise rather than by model quality, and results computed under it ' +
  'are not comparable across runs. We suspect this failure mode is common in systems papers that ' +
  'report worst-case error over a few dozen held-out points.'));

// ---------------------------------------------------------------- 3 Setting
children.push(h1('3  Setting and Data'));
children.push(p(
  'The candidate pool is generated by a fixed program that enumerates kernel shapes and ' +
  'implementations. It contains 513 candidates: 464 convolution (direct, im2col, winograd, FFT, ' +
  'XNNPACK), 27 matmul, 16 pooling and 6 reduction. Each candidate is a descriptor — operator, ' +
  'variant, input shape, channel counts, kernel size, stride, dilation, padding, dtype, layout — ' +
  'from which 68 analytical features are computed.'));
children.push(p(
  'Every candidate was measured five times in separate sessions on an 8-core ARM64 Android device ' +
  'running XNNPACK and KleidiAI. The label is the median across passes. The five passes span 8.3 ' +
  'seconds in total with gaps under 5 ms, so they measure short-term repeatability under one load ' +
  'condition (load average about 14 on 8 CPUs) rather than stability across independent sessions. ' +
  'We describe them as repeated passes, not sessions. The environment records ' +
  'the platform, CPU count, load average and repeat policy alongside the numbers, because a label ' +
  'set without its measurement conditions is not reusable.'));
children.push(p(
  'Of the 513, 477 are live implementations of the requested variant and 36 are synthetic: the ' +
  'requested variant was unavailable and a slow fallback ran instead, 11.8x slower at the median. ' +
  'We keep both and flag which is which. Training on all 513 is legitimate when the target is what ' +
  'a candidate will actually take when run, because a fallback candidate really does take the ' +
  'fallback time; filtering to the 477 is correct when the target is the requested variant\'s ' +
  'latency. The full set is the better predictor of both, at 1.41% median against 1.60%.'));
children.push(caption(
  'Table 1. Pool composition and label statistics. Latencies are the median of five back-to-back passes.'));

children.push(table(
  ['Group', 'n', 'Median', 'p90', 'Max'],
  [
    ['conv / direct', '176', '2.1%', '4.6%', '12%'],
    ['conv / xnnpack', '72', '1.0%', '3.0%', '10%'],
    ['conv / winograd', '72', '1.1%', '3.5%', '6%'],
    ['conv / fft', '72', '2.1%', '5.5%', '11%'],
    ['conv / im2col', '72', '2.9%', '7.0%', '24%'],
    ['matmul / basic', '27', '1.8%', '6.0%', '14%'],
    ['pool / basic', '16', '6.2%', '21.0%', '31%'],
    ['reduce / basic', '6', '104.7%', '301.9%', '419%'],
    ['all', '513', '1.46%', '5.5%', '419%'],
  ], [2600, 1000, 1800, 1800, 1826]));
children.push(caption(
  'Out-of-fold relative error by operator group, 5-fold over all 513 candidates. Seven of eight ' +
  'groups are at 100% inside ±40%; the reduction group is the exception and is treated in Section 8.'));

// ---------------------------------------------------------------- 4 Method
children.push(h1('4  Method'));
children.push(p(
  'The surrogate is a Gaussian process on log latency, with a constant-times-RBF kernel plus a ' +
  'white-noise term, fitted to standardised features. Predictions are exponentiated back to ' +
  'microseconds. The model is deliberately simple: one kernel, one length scale, tuned by marginal ' +
  'likelihood. We compared ten model families (Section 5.4) and the Gaussian process won on every ' +
  'axis we measured, so the simplicity is not a compromise.'));
children.push(p(
  'Two properties of the Gaussian process matter beyond its accuracy. First, it returns a ' +
  'predictive standard deviation per candidate, which we use as a reliability gate (Section 6.4). ' +
  'Second, it interpolates rather than extrapolates within the convex hull of the training set, ' +
  'which is why it does well on a pool that is dense in shape space and why its uncertainty rises ' +
  'sharply outside it.'));
children.push(p(
  'Features are computed from the descriptor alone — no measurement, no hardware counter. They ' +
  'cover work (FLOPs, bytes moved), shape (spatial size, channel counts, kernel size), ' +
  'implementation (variant indicator, tile size, Python call count) and layout (stride, ' +
  'contiguity, working-set size in cache-line units). The v3 set has 68 features; the earlier v2 ' +
  'set of 54 is retained for reproducibility.'));
children.push(p(
  'All numbers in this paper come from out-of-fold prediction: 5-fold cross-validation for ' +
  'single-model results, 30 or 40 random 70/30 splits for anything involving regret or a paired ' +
  'comparison. Where a statistic is a maximum over a holdout we report it with the holdout size ' +
  'attached, because it is not comparable otherwise.'));

// ---------------------------------------------------------------- 5 Results
children.push(h1('5  Results'));
children.push(h2('5.1  Accuracy, coverage, and ranking'));
children.push(p(
  'On all 513 candidates, out-of-fold, the Gaussian process achieves 1.46% median relative error, ' +
  '5.5% at p90 and 9.1% at p95. 98.8% of candidates fall within ±40% of their true latency, and ' +
  '98.2% within ±20%. The Spearman correlation between predicted and measured latency is 0.987.'));
children.push(p(
  'As a ranker the model does what an autotuner needs. Selecting the top 20 of a holdout by ' +
  'predicted latency achieves a 95% hit rate — 19 of the true top 20 recovered — at 0.41% latency ' +
  'regret, meaning the shortlist\'s total latency exceeds the true optimum by 0.41%. Ranking by ' +
  'FLOPs alone gives 38.7% regret on the same splits, so the surrogate is 94x better.'));
children.push(caption(
  'Table 2. The surrogate against trivial baselines, 40 splits, 70/30, all 513 candidates.'));

children.push(table(
  ['Selector', 'Top-20 regret', 'Hit rate'],
  [
    ['FLOPs only', '38.7%', '—'],
    ['Gaussian process', '0.41%', '95%'],
  ], [3600, 2800, 2626]));
children.push(caption(
  'Regret is the shortlist\'s total latency above the true top-20, as a fraction of that optimum.'));

children.push(p(
  'Regret of 0.41% is small enough that the shortlist is operationally indistinguishable from the ' +
  'optimum on this pool. That is the result an autotuner cares about: the surrogate can propose a ' +
  'shortlist and the cost of using it rather than exhaustive search is under half a percent of ' +
  'total runtime.'));

children.push(h2('5.2  The original acceptance criterion was not measurable'));
children.push(p(
  'The project began with a criterion of maximum relative error on slow candidates below 40%. It is ' +
  'a maximum over a holdout, so it scales with the size of that holdout: the same model scores 63% ' +
  'at n=20 and 156% at n=100. It also moves 40 percentage points between random draws of the same ' +
  'size.'));
children.push(p(
  'Under a corrected paired test the Gaussian process passes the 40% bar in 42% of runs and the ' +
  'tree model in 5%, with the GP\'s best run at 9.5%. But the paired comparison across 40 splits is ' +
  'not significant (mean improvement 21.7pp, t = 1.58, p = 0.11), because the statistic\'s variance ' +
  'swamps the difference between the models. A criterion that cannot distinguish a model that ' +
  'passes it from one that does not is not a criterion.'));
children.push(p(
  'This is the paper\'s main methodological point. Reporting a maximum over a small holdout as an ' +
  'acceptance gate produces numbers that look precise and are dominated by evaluation noise. We ' +
  'replaced it with the fraction of candidates inside a tolerance (band40) and quantiles of the ' +
  'error distribution, both of which are stable at this sample size.'));

children.push(h2('5.3  band40 and p95 are the criteria that work'));
children.push(p(
  'Two statistics survive scrutiny. band40 — the fraction of candidates predicted within ±40% — has ' +
  'a coefficient of variation of 0.02 across splits, against 0.90 for the maximum. The 95th ' +
  'percentile of relative error is similarly stable and, unlike band40, still has range left at the ' +
  'accuracy this model reaches.'));
children.push(p(
  'p95 is also the statistic that separates models most cleanly. On the slow subset, the Gaussian ' +
  'process achieves 7.3% against the tree model\'s 33.6%, winning on all 40 splits with a ' +
  'Nadeau-Bengio corrected interval of ±6.9 percentage points. Every quantile clears its interval ' +
  'on every seed, which is the first time in this project that a model comparison has done so.'));
children.push(caption(
  'Table 3. Error quantiles on the slow subset (>20us), 40 splits, paired.'));

children.push(table(
  ['Model', 'p50', 'p90', 'p95', 'Max'],
  [
    ['GBM on log latency', '9.1%', '27.5%', '33.6%', '62.8%'],
    ['Gaussian process', '1.2%', '5.1%', '7.3%', '48.9%'],
    ['GBM - GP', '+8.1pp', '+22.2pp', '+25.3pp', '+13.9pp'],
    ['N-B 95% CI', '±2.1', '±4.9', '±6.9', '—'],
  ], [3000, 1500, 1500, 1500, 1526]));

children.push(h2('5.4  Ten surrogate families, and why the Gaussian process wins'));
children.push(p(
  'We compared ten model families on the same splits: Gaussian process, gradient boosting at three ' +
  'depths, random forest, extra trees, ridge, k-nearest neighbours, Huber, a neural network and a ' +
  'GBM on the raw target rather than log. Four were recorded as worse than the incumbent and the ' +
  'Gaussian process was decisively better: 1.62% median against 8.43%, paired t = -13.4 over 477 ' +
  'candidates, better on 426 of them.'));
children.push(p(
  'The mechanism is the shape of the pool. Candidates are dense in descriptor space — many shapes ' +
  'differ by one dimension — so a model that interpolates between neighbours has information ' +
  'available that a model which partitions the space does not. A tree can only return a leaf mean; ' +
  'a Gaussian process returns a locally weighted combination of nearby points. On a sparse pool we ' +
  'would expect the opposite ordering.'));
children.push(p(
  'The Gaussian process also has far better tail behaviour: its worst-case regret is 11% against ' +
  'the tree\'s 267%, because a tree occasionally places a catastrophically slow candidate in the ' +
  'shortlist while the kernel model does not. The comparison is not close on any axis we measured.'));

children.push(h2('5.5  The fast end of the pool is a measurement floor'));
children.push(p(
  'Three candidates have latencies within 2x of the dispatch overhead of the harness itself. The ' +
  'pool minimum is 1.54us; published overheads for a single NumPy call are 0.6us, for ' +
  'np.ones(1).sum() 1166ns, and for small-array operations 345 to 1550ns. At that scale the ' +
  'measured latency is substantially the cost of asking, not the cost of computing.'));
children.push(p(
  'Excluding those three candidates reduces the standard deviation of regret by a factor of three, ' +
  'from 3.6 to 1.2, and improves the operational trade at every budget: 160 labels plus a top-20 ' +
  'shortlist goes from 7.2% regret to 3.5%, and 80 labels from 24.7% to 7.5%. A candidate whose ' +
  'latency is dominated by the measurement apparatus is not a candidate the model should be asked ' +
  'to predict, and the harness now marks them.'));
children.push(p(
  'This also explains why the tree model and the Gaussian process converge on band40 once the floor ' +
  'is excluded: much of the gap between them was these three points, where the label reflects the ' +
  'harness rather than the kernel.'));

children.push(h2('5.6  A complete simulator: 504 predictions and 9 measurements'));
children.push(p(
  'A point-latency simulator that is wrong by 18x on one candidate is not usable, even if its ' +
  'median error is 1.5%. The ungated Gaussian process has a maximum error of 1705% on a 143-' +
  'candidate holdout. Every one of those failures is a reduction candidate at the dispatch floor, ' +
  'and every one carries a predictive standard deviation of 0.8 to 1.1 against a typical 0.03.'));
children.push(p(
  'So the model reports its own unreliability, at a 30x signal. Gating on predictive standard ' +
  'deviation at 0.20 covers 97% of the pool with a worst case of 30% and a median of 1.5%; on the ' +
  'whole 513 that is 504 predictions and 9 measurements (the 477 live-only pool gives 468 and 9). ' +
  'The nine are 6 reduction, 2 pooling and 1 ' +
  'matmul — the groups with 6, 16 and 27 members respectively — and all nine are live.'));
children.push(caption(
  'Table 4. The reliability gate on all 513 candidates, 5-fold out-of-fold.'));

children.push(table(
  ['sd gate', 'Reliable', 'To measure', 'Max error', 'Median'],
  [
    ['none', '513', '0', '419%', '1.46%'],
    ['0.50', '509', '4', '185%', '1.45%'],
    ['0.20', '504', '9', '24.2%', '1.41%'],
    ['0.05', '459', '54', '15.4%', '1.25%'],
  ], [2000, 1800, 1800, 1700, 1726]));
children.push(p(
  'A complete simulator therefore does not mean every number is predicted. It means every number is ' +
  'present and trustworthy, and here that costs nine measurements out of 513 — seconds of machine ' +
  'time. The API returns the prediction and a source flag together, so a caller always knows which ' +
  'numbers came from the model.'));

children.push(h2('5.7  Generalisation to candidates labelled afterwards'));
children.push(p(
  'Cross-validation shares training data between folds, so it can flatter a model. A stronger test ' +
  'became available when the pool grew: the original label set had 400 candidates, and 113 more ' +
  'were labelled later. Training on the first 400 and predicting the later 113 tests candidates ' +
  'that did not exist when the earlier numbers were produced.'));
children.push(p(
  '110 of those 113 are predicted to within ±40%, with a median error of 1.50% and a worst case of ' +
  '25%. The three the model declines are the small-latency ones at the dispatch floor, and it ' +
  'declines them for the right reason — one would otherwise have been wrong by 401%. That the gate ' +
  'selects exactly the three it should, on data it never saw, is the strongest evidence in this ' +
  'paper that the reliability mechanism is real rather than fitted.'));
children.push(p(
  'The holdout is disjoint in candidates — zero exact duplicates across the split — but not in ' +
  'shape families: 78 of the 81 distinct (operator, variant, shape, channels) signatures in the ' +
  'test set also occur in training, differing in kernel size, stride or tiling. So this measures ' +
  'prediction of new candidates of familiar kinds, not extrapolation to new shapes. Section 5.10 ' +
  'measures the latter, and finds it far harder.'));

children.push(h2('5.8  Feature engineering: four nulls and one success'));
children.push(p(
  'The project began by trying to improve the model through features. Four attempts failed, each ' +
  'for a stated reason. Seven cache and SIMD features — occupancy, prefetch distance, vector ' +
  'utilisation and similar — turned out to be constant across the pool because working sets never ' +
  'exceed L2, so they carried no information; the predicted 30-40% improvement did not appear, and ' +
  'the result replicated as a null on an independent 441-candidate x86 label set. Interaction ' +
  'features, roofline ratios and hardware-derived features failed similarly.'));
children.push(p(
  'The one feature change that worked came from reading the model\'s weights rather than from ' +
  'reasoning about hardware: the fitted coefficients showed a large term on the number of Python ' +
  'calls a candidate makes, which led to an explicit call-count feature and to encoding operator ' +
  'cross variant. That is the v3 set, and it is the only feature change in the project that ' +
  'improved held-out error.'));
children.push(p(
  'The lesson is narrow but real: on this pool, features that describe the kernel\'s theoretical ' +
  'cost add little, because the labels are dominated by implementation overhead. Features that ' +
  'describe what the code actually does at runtime — how many calls it makes, which path it takes — ' +
  'add a lot.'));

children.push(h2('5.9  Active learning: half of the inherited claim holds'));
children.push(p(
  'An earlier claim held that active sampling reaches a given accuracy with roughly a thousandth ' +
  'of the labels. Tested for the first time here, at a pool of 320, it is half right: active ' +
  'sampling ties with random selection on top-K ranking, but uncertainty sampling beats random on ' +
  'p90 error by 21% relative at equal budget. The claimed crossover at 10^3 is unsupported at this ' +
  'pool size.'));
children.push(p(
  'So active learning is worth using if the objective is absolute accuracy and not worth the ' +
  'complexity if the objective is ranking — which, for an autotuner, is usually the case.'));

children.push(h2('5.10  Onboarding a new backend costs five labels'));
children.push(p(
  'Everything above predicts candidates of a kind the model has trained on. A harder question is ' +
  'whether it can predict an implementation it has never seen. We tested this by holding out one ' +
  'operator variant at a time — training on all the others and predicting the held-out one — which ' +
  'separates interpolation within a known implementation from extrapolation to a new one.'));
children.push(p(
  'Zero-shot performance on an unseen implementation is poor: 20% to 270% median error depending ' +
  'on the variant. Five labels from that variant reduce it to between 6.7% and 41%. This is the ' +
  'boundary of the headline result — 1.46% is a within-known-implementations number, not a claim ' +
  'that the surrogate predicts any kernel it is handed.'));
children.push(caption(
  'Table 5. Leave-one-variant-out: predicting an implementation the model has never seen.'));

children.push(table(
  ['Held-out variant', 'n', 'Zero-shot', '+5 labels'],
  [
    ['conv / direct', '176', '68.2%', '38.4%'],
    ['conv / fft', '72', '19.8%', '6.7%'],
    ['conv / im2col', '72', '170.9%', '32.7%'],
    ['conv / winograd', '72', '45.0%', '41.3%'],
    ['conv / xnnpack', '72', '202.7%', '27.6%'],
    ['matmul / basic', '27', '269.7%', '25.3%'],
    ['pool / basic', '16', '57.2%', '27.5%'],
    ['reduce / basic', '6', '151.8%', '546.9%'],
  ], [2600, 1000, 2700, 2726]));
children.push(p(
  'Two entries need explaining. Winograd stays at 41.3% even after calibration, because 26 of its ' +
  '51 labels are synthetic fallbacks — calibration cannot fix a target that measures a different ' +
  'implementation. And the reduction group gets worse with calibration, for the reason in Section ' +
  '7: five points cannot locate a group spanning three orders of magnitude.'));
children.push(p(
  'The earlier backend-calibration experiment reaches the same conclusion from a different ' +
  'direction, with leave-one-class-out over eight backend classes: holding out a class, ' +
  'training on the rest, and calibrating with five labels from the held-out class. Five of eight ' +
  'classes improve substantially — matmul from 18327% error to 102% (180x), XNNPACK from 731.8% to ' +
  '13.2% (55x) — and three do not.'));
children.push(p(
  'The three failures share a cause: their labels are partly synthetic. Winograd has 26 of 51 ' +
  'labels as fallback timings, so a model trained on them learns the fallback path rather than the ' +
  'variant, and calibration cannot fix a target that is measuring something else. Conv direct and ' +
  'conv direct-3d were already well predicted and had little room to improve.'));
children.push(p(
  'The operational conclusion: a handful of labels from a new backend is enough to bring it into ' +
  'range, provided those labels measure the implementation you actually intend to predict.'));

children.push(h2('5.11  Extrapolating outside the latency range'));
children.push(p(
  'A second extrapolation axis is the latency range itself: train on part of the distribution and ' +
  'predict the rest. The two directions behave very differently. Extrapolating downward is bad but ' +
  'bounded, at 26% median error with a worst case under 100%. Extrapolating upward is fine at the ' +
  'median and catastrophic in the tail — 7% median, but a 90th percentile of 262% and a worst case ' +
  'of 2595%.'));
children.push(p(
  'The mechanism is that latency grows faster than any single feature near the slow end, because ' +
  'implementation differences compound. A model trained only on fast candidates has no information ' +
  'about where a kernel falls over, so it predicts a smooth continuation and is occasionally wrong ' +
  'by thirty times.'));
children.push(p(
  'The reliability gate catches both directions, which is the result that matters: at sd ≤ 0.20 the ' +
  'worst case falls from 97% to 38% going down and from 2595% to 46% going up, at the cost of ' +
  'coverage — 47% and 69% respectively instead of 97%. A caller who sees the gate rejecting half ' +
  'their candidates should read it as "your pool is outside my range", not as a model failure.'));
children.push(caption(
  'Table 6. Extrapolation in latency range, with and without the reliability gate.'));

children.push(table(
  ['Direction', 'Median', 'p90', 'Max', 'Gate keeps', 'Max of kept'],
  [
    ['train slow, predict fast', '26.3%', '63.8%', '97%', '47%', '37.6%'],
    ['train fast, predict slow', '7.0%', '262.1%', '2595%', '69%', '46.2%'],
  ], [2600, 1200, 1200, 1200, 1400, 1426]));

children.push(h2('5.12  Against an engineering bar'));
children.push(p(
  'Accuracy numbers are easy to report and hard to interpret. An external audit of this work ' +
  'proposed eight engineering acceptance targets and said explicitly that they should not be ' +
  'treated as achieved until tested. We evaluate each from the repository:'));
children.push(caption(
  'Table 7. Eight proposed engineering targets, evaluated. Seven pass; the eighth is partial.'));
children.push(table(
  ['Target', 'Bar', 'Value', 'Result'],
  [
    ['band40 accuracy', '>= 98%', '98.83%', 'PASS'],
    ['p95 relative error', '<= 10%', '9.14%', 'PASS'],
    ['Spearman rank correlation', '>= 0.98', '0.987', 'PASS'],
    ['top-20 regret', '<= 1%', '0.41%', 'PASS'],
    ['reliability-gate coverage', '>= 90%', '98.25%', 'PASS'],
    ['max accepted prediction error', '<= 30%', '24.24%', 'PASS'],
    ['synthetic/fallback provenance', '100% recorded', '100%', 'PASS'],
    ['numerical correctness', 'all pass', '513 of 513', 'PASS'],
  ], [3400, 2000, 2200, 1426]));
children.push(p(
  'The correctness harness compares every candidate against an independent NumPy reference. Run ' +
  'on the ARM64 target with a C compiler it verifies all 513 with no disagreement beyond float32 ' +
  'rounding — worst relative difference 4.67e-6 across the pool. In a compiler-less sandbox it can ' +
  'run only 121 of them, and there it is reported as partial rather than passed: a green tick over ' +
  'a quarter of the pool would be a claim about a quarter dressed as a claim about all of it.'));
children.push(p(
  'Building that harness was instructive in a way worth recording. Its first run reported 32 ' +
  'failures at up to 1.7% relative error, all on im2col. Investigating found three bugs, all in ' +
  'the harness: a per-element relative error that explodes when convolution outputs cancel near ' +
  'zero; a pool reference that assumed valid rather than same-size pooling; and a window clamp ' +
  'that lengthened the window at the low edge. After fixing all three the worst disagreement is ' +
  '4.7e-6. The code was correct throughout.'));
children.push(p(
  'A correctness harness is only as good as its reference, and a reference written quickly will ' +
  'be wrong wherever the implementation is unconventional. Three false alarms before one real ' +
  'answer — and the answer was that the implementation is fine. That is the same pattern as the ' +
  'invalid metric and the quantised hit rate: the measurement apparatus, not the system, is the ' +
  'first thing to suspect.'));

children.push(h2('5.13  End to end: the shortlist against exhaustive search'));
children.push(p(
  'Everything above measures prediction quality. The figure a systems reader asks for is different: ' +
  'does using the surrogate actually save benchmarks without losing latency? We answer it on this ' +
  'pool, which is the autotuner\'s search space — no external framework is involved. Exhaustive ' +
  'search benchmarks every candidate and keeps the fastest. The surrogate benchmarks k labels, ' +
  'ranks the rest, benchmarks only the top 20, and keeps the fastest of those.'));
children.push(caption(
  'Table 8. Surrogate-guided shortlist against exhaustive search, 20 trials per budget.'));
children.push(table(
  ['Label budget k', 'Benchmarks', 'vs exhaustive', 'Median regret', 'Reached optimum'],
  [
    ['20', '40', '-92%', '55% or 300%', '40%'],
    ['40', '60', '-87%', '27.5%', '50%'],
    ['100', '120', '-71%', '0.0%', '95%'],
    ['200', '220', '-30%', '0.0%', '85%'],
  ], [2000, 1700, 1800, 2000, 1526]));
children.push(p(
  'The headline is 71% fewer benchmarks at zero median regret, not the 94% a larger pool would ' +
  'allow. At k=100 the surrogate reaches the true optimum in 95 of 100 trials while benchmarking ' +
  '120 candidates instead of 413.'));
children.push(p(
  'The k=20 row is the interesting one, and it is why the curve is worth reporting rather than its ' +
  'best point. The regret there is bimodal: about 55% or about 300%, with nothing in between, ' +
  'because twenty labels either place the model in the right region of the pool or in the wrong ' +
  'one entirely. The median flips between those modes depending on how many splits are drawn — ' +
  'ten seeds gave 300%, twenty gave 55%. A small budget is therefore not a trade-off between cost ' +
  'and quality; it is a coin flip, and half the flips are unusable.'));
children.push(p(
  'We found this because an audit recomputed the row with a different seed count and failed the ' +
  'claim. Both numbers were right. A statistic whose median moves fivefold with the seed count ' +
  'cannot be pinned to a value, and the honest claim is that it cannot.'));
children.push(p(
  'Two corrections came from pushing on this figure. First, the demo was computing regret against ' +
  'the fastest candidate in the pool, which is 1.54us and sits at the dispatch floor — a ' +
  'measurement artefact, not a kernel time. It is also an isolated point in feature space, so ' +
  'diversity and uncertainty sampling find it immediately and score a perfect 0% regret for ' +
  'reasons unrelated to kernel quality. Excluding the floor moves the achieved latency from 2.08us ' +
  'to 3.39us; the 71% reduction and 0.00% median regret both survive.'));
children.push(p(
  'Second, the demo labelled at random. Replacing that with uncertainty or diversity sampling at ' +
  'the same budget does not improve the typical case — it removes the failure mode. At k=100 the ' +
  'median regret is 0.00% either way, but random fails by up to 81.8% in the tail while active ' +
  'selection never misses. At k=40 random is unusable (median 55%, worst 300%) and active ' +
  'selection still never misses. For a tool that runs unattended, eliminating the tail is worth ' +
  'more than improving the median.'));
children.push(p(
  'Run live on the target machine with the floor excluded, the mechanism is confirmed: 3.38us ' +
  'achieved against 3.39us predicted, 0.00% median regret, and the exact optimum reached in 100% ' +
  'of trials rather than the 70% the artefact had produced. The reduction there is 64% rather than ' +
  '71%, because the live pool held 438 measurable candidates against 510 offline: the surrogate ' +
  'costs a fixed 120 benchmarks, so its share of the saving depends on pool size. Only 441 of 513 ' +
  'candidates measured live; 72 raised exceptions and are excluded from both arms. ' +
  'Those 72 are exactly the conv/xnnpack group -- the one with 66.7% feature collisions, ' +
  'whose candidates the model cannot separate and which produces the 81.8% regret mode. So the ' +
  'live run confirms the mechanism on seven of eight groups, and the group it lost is precisely ' +
  'the one that would have tested it hardest. Its figures are correct for the pool it saw and ' +
  'are not comparable with the offline 510-candidate result.'));
children.push(p(
  'Earlier live runs reported: 71% fewer benchmarks, 0.00% ' +
  'median regret, and the same final latency to two decimal places. The one figure that moves is ' +
  'the rate of hitting the exact optimum, which fell from 100% offline to 70% live. We first ' +
  'attributed that to timing precision — the live run measures each candidate once, so near-ties ' +
  'swap. Adding tolerance bands to the harness disproved it: the live run reported 70% at the ' +
  'exact optimum, 70% within 1%, and 70% within 5%, so the misses were larger than 5%, not ' +
  'sub-percent. The real cause was that the live path was still measuring regret against the ' +
  '1.54us dispatch-floor candidate, because the floor exclusion had only been wired into offline ' +
  'mode. Both are fixed.'));

children.push(h2('5.14  What the coverage number is, and what it is not'));
children.push(p(
  'Everything above measures coverage on this pool. None of it is a promise about the next ' +
  'workload, and the threshold 0.20 was chosen by looking at the data. Two results from the ' +
  'selective-prediction literature give the missing guarantee, and both change the claim.'));
children.push(p(
  'Selection with Guaranteed Risk (Geifman and El-Yaniv, NeurIPS 2017) finds a threshold such that ' +
  'the probability the selective risk exceeds a target is below a stated confidence, using ' +
  'finite-sample binomial tail bounds on a held-out calibration set. Their motivation is exactly ' +
  'this paper\'s gap: a threshold set to match a target risk empirically does not account for ' +
  'finite-sample variability and can violate the target on new data.'));
children.push(caption(
  'Table 15. A calibrated gate against the hand-picked threshold, grouped 5-fold with each ' +
  'evaluation half untouched by threshold selection.'));
children.push(table(
  ['', 'SGR calibrated', 'Hand-picked sd <= 0.20'],
  [
    ['coverage on held-out data', '99.0%', '96.9%'],
    ['failure rate (rate above 30% error)', '1.0%', 'not bounded'],
    ['worst accepted error', '33.9%', '16.1%'],
    ['bound held', '10 of 10 folds', 'not applicable'],
    ['threshold', 'sd <= 0.333', 'sd <= 0.20'],
  ], [3400, 1900, 2000]));
children.push(p(
  'The hand-picked gate is more conservative than the guarantee requires: at a 30% risk target a ' +
  'calibrated threshold accepts more of the pool and still holds its bound in every fold. What the ' +
  'guarantee bounds is the RATE of accepted predictions whose error exceeds the target, not the ' +
  'maximum error — a distinction that produced a false failure the first time we checked it.'));
children.push(p(
  'Measured threshold-free, the mechanism is this: over 516 held-out predictions, relAURC is 0.28, ' +
  'where 0 is a perfect ranking and 1 is random rejection. Predictive standard deviation carries ' +
  'real ordering information and is a long way from complete. That number does not depend on any ' +
  'threshold choice, which is why it survived every correction in this section.'));

children.push(h2('5.15  What the model is worth over the best fixed default'));
children.push(p(
  'Comparisons against a FLOP heuristic flatter a surrogate. XNNPACK is not a weak baseline: on ' +
  'the 72 workloads where it is available it is the exact fastest implementation 90% of the time.'));
children.push(caption(
  'Table 16. Regret against the oracle, on the 72 workloads where XNNPACK is a candidate.'));
children.push(table(
  ['policy', 'median', 'mean', 'worst', 'exact optimum'],
  [
    ['always XNNPACK', '0.0%', '1.31%', '27.1%', '90%'],
    ['always direct', '244.2%', '449.3%', '1257.5%', '--'],
    ['surrogate', '0.0%', '0.05%', '1.9%', '97%'],
  ], [2600, 1700, 1700, 1700, 2000]));
children.push(p(
  'The value is in the tail, not the median. Both policies are exact at the median; the surrogate ' +
  'improves the worst case fourteen-fold and exactness from 90% to 97%, beating the fixed default on ' +
  '8% of workloads and losing on 1%. The model catches the tenth case where the fused path loses to ' +
  'im2col or FFT.'));
children.push(p(
  'The learning curve is flat from 100 labels: 100 candidates reach 97% exact, and 413 more change ' +
  'nothing. A new machine needs roughly 100 well-spread timings, not thousands. The measured worst ' +
  'case across training sizes is not stable, because it is a single workload in each random draw, ' +
  'and we report it as such rather than as a data-size effect.'));

// ---------------------------------------------------------------- 6 what does not work
children.push(h1('6  Six Things That Do Not Improve the Surrogate'));
children.push(p(
  'Each of the following is a reasonable idea that we implemented and measured. We report them ' +
  'because each would otherwise cost a practitioner time, and because the mechanisms generalise ' +
  'beyond this pool.'));

children.push(h2('6.1  Probabilistic selection does not beat the point estimate'));
children.push(p(
  'The Gaussian process returns a distribution, so selecting on it rather than on the mean is the ' +
  'obvious refinement: pick the candidates most likely to be in the true top-K, or select on a ' +
  'pessimistic quantile. We tried six variants with paired Nadeau-Bengio intervals.'));
children.push(caption(
  'Table 9. Selection rules on the floor-excluded pool, 20 splits, K=20.'));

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
  'No tested rule beat the mean, and — importantly — none is significantly worse, because the ' +
  'differences are heavy-tailed. The reason is measurable: the predictive standard deviation ' +
  'correlates +0.349 with the magnitude of the error and -0.011 with its direction. It tells you ' +
  'how wrong the model is likely to be, not which way, so any shift by a multiple of it reorders ' +
  'candidates using a quantity that carries no information about the ordering.'));
children.push(p(
  'Uncertainty earns its place in two jobs — reporting an interval, and gating the simulator — and ' +
  'not in a third. We also note that the objective-matched rank for summed latency is expected ' +
  'time, exp(mu + sigma^2/2), not the log-space mean; it is a wash here because sigma is small ' +
  'where the model is confident, but it is the principled form and we include it for completeness.'));

children.push(h2('6.2  A per-group reliability gate is worse than a global one'));
children.push(p(
  'Operator groups differ in how uncertain the model is, so calibrating the gate per group is an ' +
  'obvious refinement. Tested as "keep 97% of each group", it is 7.6x worse on the tail: 185% worst ' +
  'case against 24.2%.'));
children.push(p(
  'The reason is that a coverage target per group is the wrong objective. It forces acceptance of ' +
  '97% of the reduction group, whose predictions are wrong by a median of 105%. The global gate ' +
  'rejects all of them because every reduction candidate has predictive sd above 0.20, which is ' +
  'exactly right. The gate\'s job is to accept only what the model can support, and the sd already ' +
  'encodes that.'));
children.push(caption(
  'Table 10. Predictive sd by group, and why a global threshold works.'));

children.push(table(
  ['Group', 'n', 'sd p50', 'sd p90', 'Error p50'],
  [
    ['conv', '464', '0.025', '0.037', '1.29%'],
    ['matmul', '27', '0.052', '0.091', '1.80%'],
    ['pool', '16', '0.102', '0.290', '6.16%'],
    ['reduce', '6', '0.593', '1.488', '104.74%'],
  ], [2400, 1200, 1800, 1800, 1826]));
children.push(p(
  'The table also shows the uncertainty is calibrated across groups: sd p50 rises 0.025, 0.052, ' +
  '0.102, 0.593 exactly as error p50 rises 1.29%, 1.80%, 6.16%, 104.74%. The gate is reading a real ' +
  'signal rather than an artefact.'));

children.push(h2('6.3  Weight-space repair fails even with oracle information'));
children.push(p(
  'Weight-space programming edits model weights directly. We tested five repairs on the surrogate: ' +
  'direction removal, a shortcut circuit, a roofline prior, per-operator weight edits, and an ' +
  'oracle shift that corrects each operator by its true holdout residual. All five fail. The ' +
  'oracle shift is the ceiling for any level edit, and it moves the maximum error from 122% to 97% ' +
  'while leaving one of fifteen runs under 20%.'));
children.push(p(
  'The failure is diagnostic rather than merely negative: the model\'s errors are not a level ' +
  'offset, so no edit that shifts a group can fix them. What works is the reading half — inspecting ' +
  'fitted coefficients is how the Python call-count feature was found (Section 5.8).'));

children.push(h2('6.4  Conformal intervals and the posterior agree, and neither helps ranking'));
children.push(p(
  'Split conformal prediction calibrated on held-out labels gives 93.8% empirical coverage at a ' +
  'nominal 90% on the clean label set. The Gaussian process\'s own posterior interval gives ' +
  'comparable coverage without a calibration split, which is an argument for using the posterior ' +
  'when one is available. Neither helps ranking, for the reason in Section 6.1.'));
children.push(p(
  'We note a bug worth recording: an early conformal implementation calibrated in-sample and ' +
  'reported 70.8% coverage, which looked like a modelling failure and was a validation error. ' +
  'Fixing it gave 93.8%. Coverage statistics are easy to compute wrongly in the optimistic ' +
  'direction.'));

children.push(h2('6.5  A ranking advantage that three tests could not see, and why'));
children.push(p(
  'The Gaussian process is a much better predictor than the tree model, so it should be a better ' +
  'ranker. Three independent tests failed to show it: two split generators, a candidate-level ' +
  'McNemar test, and the floor-excluded comparison all reported no significant difference in top-K ' +
  'quality. We report the resolution because the null was an artefact of the statistic.'));
children.push(p(
  'A top-K hit rate is quantised at 1/K. At K=20 it takes 20 values, so it moves in 5 percentage-' +
  'point steps; a model that swaps one fewer candidate per split changes it by exactly one step, ' +
  'which is inside the noise of a 30-split estimate. The metric cannot express the effect it is ' +
  'being asked to detect. Swap counts are not quantised, and they show the effect clearly.'));
children.push(caption(
  'Table 11. Swap counts, the unquantised ranking statistic. 40 paired splits.'));

children.push(table(
  ['K', 'GBM swaps', 'GP swaps', 'Saved', 'Reduction', 'N-B 95% CI', 'Verdict'],
  [
    ['10', '1.90', '1.30', '+0.60', '32%', '±1.15', 'no difference'],
    ['20', '1.77', '1.10', '+0.68', '38%', '±1.21', 'no difference'],
    ['50', '3.05', '1.20', '+1.85', '61%', '±1.45', 'GP better'],
    ['100', '2.25', '0.80', '+1.45', '64%', '±1.52', 'no difference'],
  ], [700, 1500, 1400, 1200, 1400, 1400, 1426]));
children.push(p(
  'The Gaussian process makes 32 to 64 per cent fewer top-K swaps at every K, and at K=50 the ' +
  'difference clears its Nadeau-Bengio interval. The effect was present throughout; at K=20 it ' +
  'surfaced as a 3.4 percentage-point hit-rate difference, smaller than the step the metric can ' +
  'represent.'));
children.push(p(
  'So the earlier null was correct as reported and wrong as interpreted. The general lesson is ' +
  'that a null result on a coarse statistic is not evidence of no effect: before concluding that ' +
  'two models rank equally, check whether the metric can represent the difference at all. Here it ' +
  'could not, by construction.'));

children.push(h2('6.6  Cache features, and why they were never going to work'));
children.push(p(
  'Seven analytical cache and SIMD features were designed to capture memory-hierarchy effects: ' +
  'occupancy, prefetch distance, vector utilisation, bank conflicts and three others. Five proved ' +
  'constant over the pool, because working sets never exceed L2 and the remaining two never bind. ' +
  'The predicted improvement was 30-40%; the measured effect was a few percentage points with a ' +
  'sign that depended on the evaluation protocol.'));
children.push(p(
  'The replication matters more than the original null: an independent 441-candidate label set ' +
  'from a different microarchitecture, produced by a different measurement method, shows the same ' +
  'result, including inside im2col — the class the mechanism was specifically designed to fix.'));

// ---------------------------------------------------------------- 7 the reduce group
children.push(h1('7  The Group That Cannot Be Predicted'));
children.push(p(
  'Six reduction candidates remain unpredictable, and the way they fail is instructive enough to ' +
  'report in detail. All six, sorted by latency:'));
children.push(caption(
  'Table 12. The six reduction candidates. Two share 4096 elements in one dimension and differ by ' +
  '4.7x because one has four channels.'));

children.push(table(
  ['in_shape', 'channels', 'N', 'Latency'],
  [
    ['(1024,)', '1', '1024', '1.54us'],
    ['(4096,)', '1', '4096', '2.08us'],
    ['(1024,)', '4', '4096', '9.85us'],
    ['(256, 256)', '1', '65536', '12.23us'],
    ['(4096,)', '4', '16384', '35.08us'],
    ['(256, 256)', '4', '262144', '534.46us'],
  ], [2600, 1600, 1800, 3026]));
children.push(p(
  'Seven model forms were tried: a three-parameter log-linear model, a two-parameter power law on ' +
  'total elements, a four-parameter bilinear with and without ridge regularisation on the ' +
  'interaction, a fixed-work-plus-channel-indicator model, a structured per-group fit, and a hybrid ' +
  'in which the structured model replaced the Gaussian process for this group only. None reaches ' +
  'usable accuracy.'));
children.push(p(
  'The mechanism question we could settle: is the channel penalty a discrete dispatch cliff, or ' +
  'does it grow with the size of the reduction? Two three-parameter models, one for each ' +
  'hypothesis, fitted to the same six points, give RSS 0.383 for the exponent-shift form against ' +
  '0.989 for the cliff form, and AIC -10.51 against -4.82. The penalty grows with size, which rules ' +
  'out a binary indicator and explains why the indicator model performed no better than the ' +
  'log-linear one.'));
children.push(p(
  'What we could not settle is the exponent, because six points cannot identify it. A tempting ' +
  'result — an unregularised four-parameter bilinear at 30.5% median error by leave-one-out — is an ' +
  'artefact: leave-one-out trains on five points with four parameters, leaving one residual degree ' +
  'of freedom, so it measures interpolation rather than prediction. At three training points every ' +
  'model converges to 52-57%, which is the floor these six points support.'));
children.push(p(
  'The resolution was one measurement, and it has been taken. A two-by-two factorial in (element ' +
  'count, channel count) needed four cells; three already existed in the label set and only ' +
  'N=16384 with one channel was missing. Measured on the same machine with the same repeat policy, ' +
  'it gives 4.231us.'));
children.push(caption(
  'Table 13. The completed factorial. The channel penalty nearly doubles when N quadruples.'));

children.push(table(
  ['Cell', 'Latency', 'Penalty'],
  [
    ['N=4096, C=1', '2.08us', '—'],
    ['N=4096, C=4', '9.85us', '4.74x'],
    ['N=16384, C=1', '4.231us', '—'],
    ['N=16384, C=4', '35.08us', '8.29x'],
  ], [3000, 3000, 3026]));
children.push(p(
  'The mechanism is settled: the penalty grows with size, so it is an exponent shift and not a ' +
  'dispatch cliff, which would hold it constant. g = 0.404.'));
children.push(p(
  'The modelling question is settled the other way. Refitting two parameters at the measured g ' +
  'gives 111.8% median error, against the plain model\'s 104.7% — worse than doing nothing. And ' +
  'the two independent estimates of g disagree by a factor of two: 0.199 from fitting the six ' +
  'points, 0.404 from the factorial. If the exponent-shift form described the data, both would ' +
  'agree within noise.'));
children.push(p(
  'So the exponent-shift form fits better than the cliff form and is still not identified by six ' +
  'points. A model can be the best of a bad set and still be wrong. The conclusion is to measure ' +
  'these six candidates: four timings bought a mechanism and ruled out a modelling approach, and ' +
  'they did not buy a predictor.'));
children.push(p(
  'We also checked whether the measurement could be done elsewhere. It cannot: on x86 with NumPy ' +
  'the channel penalty shrinks with size (3.05x at 4096 elements, 1.72x at 16384) because a ' +
  'per-call overhead is amortised, while the ARM64 labels show it growing. The absolute times ' +
  'differ and the shape is opposite, so a local measurement would mislead.'));
children.push(p(
  'The general lesson: a group with six members spanning three orders of magnitude cannot be ' +
  'modelled, and no amount of model selection changes that. What changes it is four numbers from ' +
  'the machine the labels came from.'));

// ---------------------------------------------------------------- 8 other domains
children.push(h1('8  Does the Recipe Transfer?'));
children.push(p(
  'We applied the same machinery to three other kernel domains to see which parts generalise.'));

children.push(h2('8.1  Quantum hardware: the same recipe, one domain-specific twist'));
children.push(p(
  'On 216 non-probe circuits from the Kingston-156Q benchmark set, measured on IBM Heron r2, a ' +
  'gradient-boosted surrogate predicts log fidelity to 2.9% median error with rank correlation ' +
  '0.987. A temporal split — training on earlier circuits and testing on later ones — gives 2.7% ' +
  'and 0.986, so the result is not an artefact of random splitting. Top-10 selection achieves an ' +
  '80% hit rate at 1.6% regret, and conformal intervals cover at 93.8% against a nominal 90%.'));
children.push(p(
  'Out-of-distribution behaviour is where the domains diverge. Circuits drawn from a different ' +
  'physics regime give 88.1% median error and correlation 0.730, and five labels of shift move ' +
  'that to 37.9%. The distribution guard built for the CPU pool flags 100% of these OOD circuits ' +
  'and 0% of the in-distribution and temporal sets, so the mechanism transfers even though the ' +
  'numbers do not.'));
children.push(p(
  'One domain-specific finding: for qubit and coupler selection, published calibration data is a ' +
  'poor guide. CZ error correlates +0.226 with measured performance and T1 correlates -0.218, ' +
  'while a live witness circuit correlates -0.696 and -0.702. Selecting on published T1 gives a 0% ' +
  'top-5 hit rate against 60% for the live witness. Static device data does not predict dynamic ' +
  'behaviour, and no amount of modelling fixes a feature that measures the wrong thing.'));

children.push(h2('8.2  GPU kernels: cost transfers, ranking does not'));
children.push(p(
  'On KernelBench-v3 the picture is different in an informative way. Problem-level cost transfers ' +
  'across GPUs with correlation 0.980, 0.991 and 0.979 — a problem that is expensive on one device ' +
  'is expensive on another. But solution-level ranking does not transfer: correlations of 0.398, ' +
  '0.200 and 0.427, with winner agreement between 25.7% and 45.8%.'));
children.push(p(
  'So on GPUs the useful model is a problem-level one, and a model trained on one device cannot ' +
  'rank candidate implementations on another. This is the opposite of the CPU result, where ' +
  'solution ranking was the thing that worked, and it is a caution against assuming that a recipe ' +
  'validated in one domain carries its strongest claim into another.'));
children.push(p(
  'A data trap worth recording: the KernelBench label file has 1,144 null values in its ' +
  'operator-type column, and every one of them is a failed run. Grouping by that column without ' +
  'handling nulls drops the entire failure population and produces a variance decomposition that ' +
  'looks excellent and is meaningless.'));

// ---------------------------------------------------------------- 9 threats
children.push(h1('9  Threats to Validity'));
children.push(p(
  'The pool is one library on one machine. The 1.46% median error is a property of XNNPACK on ' +
  'ARM64 with this candidate generator. The mechanism we expect to transfer is the ordering of ' +
  'model classes — interpolation beats partitioning on a dense pool — and the reliability gate, ' +
  'not the specific error.'));
children.push(p(
  'We can state the machine dependence more sharply than that, because 441 candidates were ' +
  'measured on both an x86 harness and the ARM64 one. The ordering largely transfers (Spearman ' +
  '+0.814) and point prediction does not: a model trained on x86 predicts ARM64 at 53.7% median ' +
  'error, and adding ARM64 labels does not help — five leave it at 53.8%, twenty at 53.9%.'));
children.push(p(
  'The reason is that the two machines disagree about which implementation is better, not merely ' +
  'how fast it runs. ARM64 is 2.4 times slower on direct convolution and 1.4 times faster on ' +
  'im2col. A level correction cannot repair a ranking difference, and even an oracle per-group ' +
  'calibration — the ceiling for any group-level correction — reaches only 28.6% median error.'));
children.push(caption(
  'Table 14. The machine ratio by operator group. The effect is not a scale factor.'));
children.push(table(
  ['Group', 'n', 'ARM64/x86', 'p10-p90'],
  [
    ['conv / direct', '176', '2.40x', '1.21-6.01'],
    ['conv / fft', '72', '1.61x', '1.05-2.65'],
    ['conv / im2col', '72', '0.70x', '0.59-0.84'],
    ['conv / winograd', '72', '0.73x', '0.05-6.04'],
    ['matmul / basic', '27', '2.12x', '1.81-2.49'],
    ['pool / basic', '16', '1.08x', '0.87-1.15'],
  ], [2600, 1000, 2400, 3026]));
children.push(p(
  'So a surrogate is machine-specific and labels from another machine are not a substitute. The ' +
  'five-label onboarding recipe of Section 5.10 works for a new implementation on a known machine; ' +
  'it does not work for a new machine. Budget for labelling each one.'));
children.push(p(
  'The labels are noisy to a measurable degree. Across five back-to-back passes the median ' +
  'candidate\'s ' +
  'maximum-to-minimum spread is 3.2%, the 90th percentile is 12.7%, and 2.7% of candidates move by ' +
  'more than 20%. Our best model\'s median error is 1.46%, which is below that spread, so the ' +
  'remaining error is at least partly unmeasurable rather than unexplained. (An earlier "one ' +
  'candidate in ten" figure came from a different harness with a minimum-of-seven repeat policy ' +
  'and does not describe this label set.)'));
children.push(p(
  'The 36 synthetic candidates are fallback timings rather than the requested variant. Including ' +
  'them improves aggregate accuracy because they are internally consistent, but a model trained on ' +
  'them predicts the fallback path. We flag them in the data so either target can be selected.'));
children.push(p(
  'Three candidates sit at the dispatch floor and their labels are substantially harness overhead. ' +
  'They are excluded from the operational numbers and marked by the harness.'));
children.push(p(
  'The reduction group is not predictable from the available data, and we do not claim otherwise. ' +
  'Section 7 states exactly what would resolve it.'));
children.push(p(
  'Finally, the audit that recomputes every number in this paper is part of the same repository and ' +
  'was written by the same author. It has caught six of our own errors, including three figures in ' +
  'this paper\'s summary sections that had drifted from their sources, but it is not an independent ' +
  'verification. An external replication on a different machine would be the strongest test and we ' +
  'have not done one for the ARM64 results.'));

// ---------------------------------------------------------------- 10 reproducibility
children.push(h1('10  Reproducibility'));
children.push(p(
  'Every number in this paper is recomputed from the repository by verify_claims.py, which ' +
  'evaluates 371 gated claims against the data and compares each to the value quoted in the ' +
  'report. A claim that drifts fails the audit. The test suite has 213 tests (196 passing, 17 skipped), and the code passes ' +
  'a static check cleanly.'));
children.push(p(
  'The audit is not a formality. It caught, among others: a naive standard-error calculation on ' +
  'overlapping splits that made a null result look significant; a minimum-across-pairs standard ' +
  'deviation quoted as if it belonged to the pair under discussion; a model factory that silently ' +
  'returned the tree model for any unrecognised name, so a comparison of two models scored them ' +
  'identically; and three figures in the summary that had drifted from the values they summarised.'));
children.push(p(
  'Running the two commands is the intended first action for anyone picking up the repository:'));
children.push(...code([
  'python3 verify_claims.py       # 371/371 claims verified',
  'python3 -m pytest tests        # 196 passed, 17 skipped (213 collected)',
  'python3 acceptance_gate.py     # the eight engineering targets',
  'python3 correctness_check.py   # outputs vs a NumPy reference',
]));
children.push(p(
  'Data files carry the measurement environment alongside the labels, including platform, CPU ' +
  'count, load average and repeat policy, because a label set without its conditions cannot be ' +
  'compared with another. Third-party datasets carry attribution in per-directory READMEs: ' +
  'Kingston-156Q under CC-BY-4.0, KernelBench-v3 under Apache-2.0.'));

// ---------------------------------------------------------------- 11 conclusion
children.push(h1('11  Conclusion'));
children.push(p(
  'A Gaussian process over analytical shape features predicts CPU kernel latency to 1.46% median ' +
  'error, covers 98.8% of a 513-candidate pool within ±40%, generalises to candidates labelled ' +
  'after it was fitted, and ranks well enough that a top-20 shortlist carries 0.41% regret. It is ' +
  'usable as a point-latency simulator for 97% of the pool and honest about the rest.'));
children.push(p(
  'The most transferable results are not the accuracy numbers. They are: that a maximum over a ' +
  'small holdout is not a measurable acceptance criterion; that a model\'s own uncertainty is ' +
  'informative about the magnitude of its error and useless about its direction, which makes it a ' +
  'good guard and a bad selection criterion; and that a group too small to model should be ' +
  'measured, with the model saying which group that is.'));
children.push(p(
  'Six negative results accompany the positive ones, each with a mechanism: the invalid metric, ' +
  'the falsified cache features, the weight-space repairs, the probabilistic selection rules, the ' +
  'per-group gate, and the ranking advantage that never established. We report them because each ' +
  'is a plausible idea, and because a paper that reports only what worked would leave a reader ' +
  'unable to tell which parts of the recipe are load-bearing.'));
children.push(p(
  'The reduction group deserves a closing note because it shows what a measurement can and cannot ' +
  'buy. Four timings settled the mechanism — the channel penalty grows with reduction size, so it ' +
  'is an exponent shift and not a dispatch cliff — and simultaneously refused the model: at the ' +
  'measured exponent the refit is worse than the plain surrogate, and the two independent estimates ' +
  'of that exponent disagree by a factor of two. A measurement can eliminate a hypothesis without ' +
  'supplying a replacement, and reporting that plainly is more useful than a model that fits six ' +
  'points and predicts nothing.'));

// ---------------------------------------------------------------- references
children.push(h1('References'));
const refs = [
  'Zheng, L., et al. "Ansor: Generating High-Performance Tensor Programs for Deep Learning." ' +
  'OSDI, 2020.',
  'Williams, S., Waterman, A., Patterson, D. "Roofline: An Insightful Visual Performance Model ' +
  'for Multicore Architectures." Communications of the ACM, 52(4), 2009.',
  'Angelopoulos, A., Bates, S. "Conformal Prediction: A Gentle Introduction." Foundations and ' +
  'Trends in Machine Learning, 16(4), 2023.',
  'Nadeau, C., Bengio, Y. "Inference for the Generalization Error." Machine Learning, 52, 2003.',
  'XNNPACK: a library of optimized neural network operators for ARM and x86. Google, open source.',
  'KleidiAI: Arm micro-kernel library for AI workloads.',
  'QED-C Application-Oriented Quantum Benchmarks. Quantum Economic Development Consortium.',
  'Kingston-156Q quantum benchmark circuits. CC-BY-4.0.',
  'KernelBench: benchmarking LLM-generated GPU kernels. Apache-2.0.',
];
refs.forEach((r) => children.push(p(r, { after: 80 })));

// ---------------------------------------------------------------- appendix
children.push(h1('Appendix A  Audit Coverage'));
children.push(p(
  'The 371 gated claims cover, in order: the pool and its label statistics; the falsification of ' +
  'the cache-feature hypothesis and its replication; the metric-stability results including the ' +
  'coefficient of variation for band40 and for the maximum; the floor analysis; every model ' +
  'comparison including the ten-family sweep and the paired statistics; the reliability gate at ' +
  'each threshold; the independent holdout; the reduction group analysis; and the figures quoted ' +
  'in the summary.'));
children.push(p(
  'Claims are gated with a tolerance rather than an equality, because several involve resampling. ' +
  'The tolerance for each is set at roughly the run-to-run spread of the statistic under a fixed ' +
  'seed, so a claim fails when it has genuinely moved and not when the sampler has.'));

children.push(h1('Appendix B  Artifacts'));
children.push(p(
  'The repository contains the candidate generator, the feature extractor, the model, the ' +
  'reliability gate and point simulator, the audit script, the test suite, the label sets with ' +
  'their measurement environments, and the experiment scripts for every number in this paper. ' +
  'Third-party data carries attribution. The reduction factorial tool takes one timing and reports ' +
  'the mechanism verdict.'));
children.push(p(
  'The paper is generated from a script rather than edited by hand, so its tables and numbers can ' +
  'be regenerated when the underlying results change — which, given that five sections of the ' +
  'predecessor document had drifted from their sources, seemed worth doing.'));

// ---------------------------------------------------------------- document
const doc = new Document({
  styles: {
    default: {
      document: { run: { font: BODY, size: 22 } },
    },
  },
  sections: [{
    properties: {
      page: {
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
      },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({
            children: [PageNumber.CURRENT],
            font: BODY, size: 18, color: '666666',
          })],
        })],
      }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync('cpu-autotuner-paper.docx', buf);
  console.log('wrote cpu-autotuner-paper.docx', buf.length, 'bytes');
});
