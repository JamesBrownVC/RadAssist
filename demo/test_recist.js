// Test script to verify RECIST calculations for all 4 demo patients

const PATIENTS = [
    {
        id: 'sd', name: 'Stable Disease', category: 'SD', color: '#3b82f6',
        data: {
            patient_id: 'PT-2024-001', study_id: 'CT-CHEST-0042',
            history: [
                { label: 'Baseline', targets: [25.0, 18.0, 12.0], report: 'F1: 25mm RUL spiculated nodule. F2: 18mm LLL GGO. F3: 12mm RML solid nodule.' },
                { label: 'Month 3', targets: [24.0, 17.0, 13.0], report: 'F1: 24mm RUL nodule, stable. F2: 17mm LLL GGO. F3: 13mm RML nodule.' },
                { label: 'Month 6', targets: [23.0, 18.0, 12.5], report: 'F1: 23mm RUL nodule. F2: 18mm LLL GGO. F3: 12.5mm RML nodule.' },
            ],
            current: [{ id: 'F1', diameter_mm: 24.0 }, { id: 'F2', diameter_mm: 17.5 }, { id: 'F3', diameter_mm: 13.0 }],
            non_target_prog: false,
        },
    },
    {
        id: 'pd', name: 'Progressive Disease', category: 'PD', color: '#ef4444',
        data: {
            patient_id: 'PT-2024-002', study_id: 'CT-CHEST-0087',
            history: [
                { label: 'Baseline', targets: [40.0, 20.0], report: 'F1: 40mm LUL mass, irregular margins. F2: 20mm RLL nodule.' },
                { label: 'Month 3', targets: [35.0, 18.0], report: 'F1: 35mm LUL mass, initial response. F2: 18mm RLL, decreased.' },
                { label: 'Month 6', targets: [30.0, 15.0], report: 'F1: 30mm LUL mass, continued shrinkage. F2: 15mm RLL.' },
            ],
            current: [{ id: 'F1', diameter_mm: 45.0 }, { id: 'F2', diameter_mm: 22.0 }],
            non_target_prog: false,
        },
    },
    {
        id: 'pr', name: 'Partial Response', category: 'PR', color: '#10b981',
        data: {
            patient_id: 'PT-2024-003', study_id: 'CT-CHEST-0201',
            history: [
                { label: 'Baseline', targets: [50.0, 30.0, 20.0], report: 'F1: 50mm RUL mass. F2: 30mm lingula nodule. F3: 20mm RLL nodule.' },
                { label: 'Month 3', targets: [40.0, 22.0, 15.0], report: 'F1: 40mm RUL mass, decreasing. F2: 22mm lingula. F3: 15mm RLL.' },
            ],
            current: [{ id: 'F1', diameter_mm: 30.0 }, { id: 'F2', diameter_mm: 18.0 }, { id: 'F3', diameter_mm: 10.0 }],
            non_target_prog: false,
        },
    },
    {
        id: 'cr', name: 'Complete Response', category: 'CR', color: '#6366f1',
        data: {
            patient_id: 'PT-2024-004', study_id: 'CT-CHEST-0315',
            history: [
                { label: 'Baseline', targets: [20.0, 15.0], report: 'F1: 20mm RUL nodule, homogeneous. F2: 15mm LLL nodule.' },
                { label: 'Month 3', targets: [10.0, 8.0], report: 'F1: 10mm RUL, significant decrease. F2: 8mm LLL, decreased.' },
                { label: 'Month 6', targets: [5.0, 3.0], report: 'F1: 5mm RUL residual scar. F2: 3mm LLL barely visible.' },
            ],
            current: [],
            non_target_prog: false,
        },
    },
];

function hungarianMatch(prior, current, tol = 5.0) {
    const matched = [], usedP = new Set(), usedC = new Set();
    for (let ci = 0; ci < current.length; ci++) {
        let bj = -1, bd = Infinity;
        for (let pi = 0; pi < prior.length; pi++) {
            if (usedP.has(pi)) continue;
            const d = Math.abs(prior[pi] - current[ci]);
            if (d <= tol && d < bd) { bd = d; bj = pi; }
        }
        if (bj >= 0) {
            matched.push({ prior: prior[bj], current: current[ci], diff: current[ci] - prior[bj], confidence: Math.round(Math.max(0, 1 - bd / tol) * 1000) / 1000 });
            usedP.add(bj); usedC.add(ci);
        }
    }
    return { matched, unmatched: current.filter((_, i) => !usedC.has(i)) };
}

function computeRECIST(p) {
    const d = p.data, bl = d.history[0].targets, t1 = d.history[d.history.length - 1].targets;
    const cur = d.current.map(f => f.diameter_mm);
    const sodBl = bl.reduce((a, b) => a + b, 0), sodCur = cur.reduce((a, b) => a + b, 0);
    const hSods = d.history.map(h => h.targets.reduce((a, b) => a + b, 0));
    const sodNadir = Math.min(...hSods);
    const mr = hungarianMatch(t1, cur), tn = mr.unmatched, nt = d.non_target_prog;
    let cat, reason;
    if (sodBl > 0 && sodCur === 0 && tn.length === 0 && !nt) { cat = 'CR'; reason = 'All target lesions resolved'; }
    else if (tn.length > 0) { cat = 'PD'; reason = `New lesion detected (${tn.length} new)`; }
    else if (nt) { cat = 'PD'; reason = 'Non-target progression'; }
    else {
        const pN = sodNadir > 0 ? 100 * (sodCur - sodNadir) / sodNadir : 0, aI = sodCur - sodNadir;
        if (pN >= 20 && aI >= 5) { cat = 'PD'; reason = `Size progression (+${pN.toFixed(1)}% from nadir, +${aI.toFixed(1)}mm)`; }
        else { const pB = sodBl > 0 ? 100 * (sodCur - sodBl) / sodBl : 0; if (pB <= -30) { cat = 'PR'; reason = `Response: ${pB.toFixed(1)}% from baseline`; } else { cat = 'SD'; reason = 'No significant change'; } }
    }
    return { category: cat, reason, sodBaseline: sodBl, sodCurrent: sodCur, sodNadir, historySods: hSods, matchResult: mr, trueNew: tn, currentCount: cur.length };
}

console.log('='.repeat(80));
console.log('RECIST 1.1 VERIFICATION FOR 4 DEMO PATIENTS');
console.log('='.repeat(80));

PATIENTS.forEach((patient, idx) => {
    console.log(`\n${'='.repeat(80)}`);
    console.log(`PATIENT ${idx + 1}: ${patient.name} (Expected: ${patient.category})`);
    console.log(`ID: ${patient.data.patient_id}`);
    console.log('='.repeat(80));

    const d = patient.data;
    const bl = d.history[0].targets;
    const t1 = d.history[d.history.length - 1].targets;
    const cur = d.current.map(f => f.diameter_mm);

    console.log('\nHISTORY:');
    d.history.forEach((h, i) => {
        const sod = h.targets.reduce((a, b) => a + b, 0);
        console.log(`  ${h.label}: [${h.targets.join(', ')}] = SOD ${sod}mm`);
    });

    console.log(`\nCURRENT: [${cur.join(', ')}] = SOD ${cur.reduce((a, b) => a + b, 0)}mm`);

    const result = computeRECIST(patient);

    console.log('\nCALCULATIONS:');
    console.log(`  Baseline SOD: ${result.sodBaseline}mm`);
    console.log(`  Current SOD: ${result.sodCurrent}mm`);
    console.log(`  Nadir SOD: ${result.sodNadir}mm`);
    console.log(`  Historical SODs: [${result.historySods.join(', ')}]`);

    console.log(`\nMATCHING (t1=[${t1.join(', ')}] vs cur=[${cur.join(', ')}], tolerance=5mm):`);
    if (result.matchResult.matched.length > 0) {
        console.log('  Matched lesions:');
        result.matchResult.matched.forEach(m => {
            console.log(`    Prior ${m.prior}mm -> Current ${m.current}mm (diff: ${m.diff > 0 ? '+' : ''}${m.diff.toFixed(1)}mm, confidence: ${(m.confidence * 100).toFixed(0)}%)`);
        });
    }
    if (result.trueNew.length > 0) {
        console.log(`  Unmatched (new) lesions: [${result.trueNew.join(', ')}]mm`);
    } else {
        console.log('  No unmatched lesions');
    }

    console.log('\nRECIST CHECKS:');

    // CR check
    const isCR = result.sodBaseline > 0 && result.sodCurrent === 0 && result.trueNew.length === 0 && !d.non_target_prog;
    console.log(`  CR check: sodBl(${result.sodBaseline}) > 0 && sodCur(${result.sodCurrent}) === 0 && no new && no NT prog = ${isCR}`);

    // PD new lesion
    console.log(`  PD (new lesion): unmatched.length(${result.trueNew.length}) > 0 = ${result.trueNew.length > 0}`);

    // PD non-target
    console.log(`  PD (non-target): ${d.non_target_prog}`);

    // PD size
    const pctFromNadir = result.sodNadir > 0 ? 100 * (result.sodCurrent - result.sodNadir) / result.sodNadir : 0;
    const absIncr = result.sodCurrent - result.sodNadir;
    const isPDsize = pctFromNadir >= 20 && absIncr >= 5;
    console.log(`  PD (size): (${result.sodCurrent} - ${result.sodNadir}) / ${result.sodNadir} = ${pctFromNadir.toFixed(2)}% >= 20% AND abs(${absIncr.toFixed(1)}mm) >= 5mm = ${isPDsize}`);

    // PR check
    const pctFromBaseline = result.sodBaseline > 0 ? 100 * (result.sodCurrent - result.sodBaseline) / result.sodBaseline : 0;
    const isPR = pctFromBaseline <= -30;
    console.log(`  PR check: (${result.sodCurrent} - ${result.sodBaseline}) / ${result.sodBaseline} = ${pctFromBaseline.toFixed(2)}% <= -30% = ${isPR}`);

    console.log('\nRESULT:');
    console.log(`  Computed: ${result.category}`);
    console.log(`  Expected: ${patient.category}`);
    console.log(`  Reason: ${result.reason}`);
    console.log(`  Match: ${result.category === patient.category ? '✓ CORRECT' : '✗ MISMATCH'}`);
});

console.log('\n' + '='.repeat(80));
console.log('SUMMARY');
console.log('='.repeat(80));

const results = PATIENTS.map((p, idx) => {
    const result = computeRECIST(p);
    return {
        patient: `Patient ${idx + 1} (${p.name})`,
        expected: p.category,
        computed: result.category,
        match: result.category === p.category,
        reason: result.reason
    };
});

results.forEach(r => {
    const status = r.match ? '✓' : '✗';
    console.log(`${status} ${r.patient}: Expected ${r.expected}, Got ${r.computed} - ${r.reason}`);
});

const allMatch = results.every(r => r.match);
console.log('\n' + (allMatch ? '✓ ALL PATIENTS CORRECT' : '✗ SOME PATIENTS INCORRECT'));
