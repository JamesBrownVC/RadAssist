// Test script with FIXED matching algorithm using hybrid tolerance

const PATIENTS = [
    {
        id: 'sd', name: 'Stable Disease', category: 'SD',
        data: {
            patient_id: 'PT-2024-001',
            history: [
                { label: 'Baseline', targets: [25.0, 18.0, 12.0] },
                { label: 'Month 3', targets: [24.0, 17.0, 13.0] },
                { label: 'Month 6', targets: [23.0, 18.0, 12.5] },
            ],
            current: [{ diameter_mm: 24.0 }, { diameter_mm: 17.5 }, { diameter_mm: 13.0 }],
            non_target_prog: false,
        },
    },
    {
        id: 'pd', name: 'Progressive Disease', category: 'PD',
        data: {
            patient_id: 'PT-2024-002',
            history: [
                { label: 'Baseline', targets: [40.0, 20.0] },
                { label: 'Month 3', targets: [35.0, 18.0] },
                { label: 'Month 6', targets: [30.0, 15.0] },
            ],
            current: [{ diameter_mm: 45.0 }, { diameter_mm: 22.0 }],
            non_target_prog: false,
        },
    },
    {
        id: 'pr', name: 'Partial Response', category: 'PR',
        data: {
            patient_id: 'PT-2024-003',
            history: [
                { label: 'Baseline', targets: [50.0, 30.0, 20.0] },
                { label: 'Month 3', targets: [40.0, 22.0, 15.0] },
            ],
            current: [{ diameter_mm: 30.0 }, { diameter_mm: 18.0 }, { diameter_mm: 10.0 }],
            non_target_prog: false,
        },
    },
    {
        id: 'cr', name: 'Complete Response', category: 'CR',
        data: {
            patient_id: 'PT-2024-004',
            history: [
                { label: 'Baseline', targets: [20.0, 15.0] },
                { label: 'Month 3', targets: [10.0, 8.0] },
                { label: 'Month 6', targets: [5.0, 3.0] },
            ],
            current: [],
            non_target_prog: false,
        },
    },
];

// ORIGINAL matching function (broken)
function hungarianMatchOriginal(prior, current, tol = 5.0) {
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

// FIXED matching function with hybrid tolerance
function hungarianMatchFixed(prior, current, tolAbsolute = 5.0, tolPct = 0.50) {
    const matched = [], usedP = new Set(), usedC = new Set();
    for (let ci = 0; ci < current.length; ci++) {
        let bj = -1, bd = Infinity;
        for (let pi = 0; pi < prior.length; pi++) {
            if (usedP.has(pi)) continue;
            const d = Math.abs(prior[pi] - current[ci]);
            const tol = Math.max(tolAbsolute, prior[pi] * tolPct);  // Hybrid tolerance
            if (d <= tol && d < bd) { bd = d; bj = pi; }
        }
        if (bj >= 0) {
            const tol = Math.max(tolAbsolute, prior[bj] * tolPct);
            matched.push({
                prior: prior[bj],
                current: current[ci],
                diff: current[ci] - prior[bj],
                tolerance: tol,
                confidence: Math.round(Math.max(0, 1 - bd / tol) * 1000) / 1000
            });
            usedP.add(bj); usedC.add(ci);
        }
    }
    return { matched, unmatched: current.filter((_, i) => !usedC.has(i)) };
}

// IMPROVED RECIST computation with PR checked before new lesions
function computeRECIST(p, useFixed = false) {
    const d = p.data, bl = d.history[0].targets, t1 = d.history[d.history.length - 1].targets;
    const cur = d.current.map(f => f.diameter_mm);
    const sodBl = bl.reduce((a, b) => a + b, 0), sodCur = cur.reduce((a, b) => a + b, 0);
    const hSods = d.history.map(h => h.targets.reduce((a, b) => a + b, 0));
    const sodNadir = Math.min(...hSods);
    const mr = useFixed ? hungarianMatchFixed(t1, cur) : hungarianMatchOriginal(t1, cur);
    const tn = mr.unmatched, nt = d.non_target_prog;

    let cat, reason;

    // CR check
    if (sodBl > 0 && sodCur === 0 && tn.length === 0 && !nt) {
        cat = 'CR';
        reason = 'All target lesions resolved';
    }
    // Non-target progression (highest priority after CR)
    else if (nt) {
        cat = 'PD';
        reason = 'Non-target progression';
    }
    // Check PR BEFORE new lesion PD (FIXED ORDER)
    else {
        const pB = sodBl > 0 ? 100 * (sodCur - sodBl) / sodBl : 0;
        if (pB <= -30) {
            cat = 'PR';
            reason = `Response: ${pB.toFixed(1)}% from baseline`;
        }
        else if (tn.length > 0) {
            cat = 'PD';
            reason = `New lesion detected (${tn.length} new)`;
        }
        else {
            const pN = sodNadir > 0 ? 100 * (sodCur - sodNadir) / sodNadir : 0;
            const aI = sodCur - sodNadir;
            if (pN >= 20 && aI >= 5) {
                cat = 'PD';
                reason = `Size progression (+${pN.toFixed(1)}% from nadir, +${aI.toFixed(1)}mm)`;
            }
            else {
                cat = 'SD';
                reason = 'No significant change';
            }
        }
    }

    return { category: cat, reason, sodBaseline: sodBl, sodCurrent: sodCur, sodNadir, historySods: hSods, matchResult: mr, trueNew: tn, currentCount: cur.length };
}

console.log('='.repeat(80));
console.log('COMPARISON: ORIGINAL vs FIXED RECIST ALGORITHM');
console.log('='.repeat(80));

console.log('\nFIXES APPLIED:');
console.log('1. Hybrid tolerance: max(5mm, 50% of prior diameter)');
console.log('2. Check PR BEFORE new lesion PD');
console.log('='.repeat(80));

PATIENTS.forEach((patient, idx) => {
    console.log(`\n${'='.repeat(80)}`);
    console.log(`PATIENT ${idx + 1}: ${patient.name}`);
    console.log(`Expected Classification: ${patient.category}`);
    console.log('='.repeat(80));

    const d = patient.data;
    const t1 = d.history[d.history.length - 1].targets;
    const cur = d.current.map(f => f.diameter_mm);

    console.log(`\nMost recent prior (t1): [${t1.join(', ')}]`);
    console.log(`Current: [${cur.join(', ')}]`);

    // Run both versions
    const resultOriginal = computeRECIST(patient, false);
    const resultFixed = computeRECIST(patient, true);

    console.log('\n' + '-'.repeat(80));
    console.log('ORIGINAL ALGORITHM (5mm absolute tolerance):');
    console.log('-'.repeat(80));

    if (resultOriginal.matchResult.matched.length > 0) {
        console.log('Matched:');
        resultOriginal.matchResult.matched.forEach(m => {
            console.log(`  ${m.prior}mm -> ${m.current}mm (diff: ${m.diff > 0 ? '+' : ''}${m.diff.toFixed(1)}mm, conf: ${(m.confidence * 100).toFixed(0)}%)`);
        });
    }
    if (resultOriginal.trueNew.length > 0) {
        console.log(`Unmatched (new): [${resultOriginal.trueNew.join(', ')}]mm`);
    } else {
        console.log('No unmatched lesions');
    }

    const origMatch = resultOriginal.category === patient.category ? '✓' : '✗';
    console.log(`\nResult: ${resultOriginal.category} - ${resultOriginal.reason}`);
    console.log(`Status: ${origMatch} ${resultOriginal.category === patient.category ? 'CORRECT' : 'WRONG'}`);

    console.log('\n' + '-'.repeat(80));
    console.log('FIXED ALGORITHM (hybrid: max(5mm, 50% of prior)):');
    console.log('-'.repeat(80));

    if (resultFixed.matchResult.matched.length > 0) {
        console.log('Matched:');
        resultFixed.matchResult.matched.forEach(m => {
            console.log(`  ${m.prior}mm -> ${m.current}mm (diff: ${m.diff > 0 ? '+' : ''}${m.diff.toFixed(1)}mm, tol: ${m.tolerance.toFixed(1)}mm, conf: ${(m.confidence * 100).toFixed(0)}%)`);
        });
    }
    if (resultFixed.trueNew.length > 0) {
        console.log(`Unmatched (new): [${resultFixed.trueNew.join(', ')}]mm`);
    } else {
        console.log('No unmatched lesions');
    }

    const fixedMatch = resultFixed.category === patient.category ? '✓' : '✗';
    console.log(`\nResult: ${resultFixed.category} - ${resultFixed.reason}`);
    console.log(`Status: ${fixedMatch} ${resultFixed.category === patient.category ? 'CORRECT' : 'WRONG'}`);

    if (resultOriginal.category !== resultFixed.category || resultOriginal.reason !== resultFixed.reason) {
        console.log('\n⚠️  DIFFERENCE DETECTED:');
        console.log(`   Original: ${resultOriginal.category} - ${resultOriginal.reason}`);
        console.log(`   Fixed:    ${resultFixed.category} - ${resultFixed.reason}`);
    }
});

console.log('\n' + '='.repeat(80));
console.log('SUMMARY');
console.log('='.repeat(80));

const summaryOrig = PATIENTS.map((p, idx) => {
    const r = computeRECIST(p, false);
    return { patient: `P${idx + 1}`, expected: p.category, computed: r.category, match: r.category === p.category };
});

const summaryFixed = PATIENTS.map((p, idx) => {
    const r = computeRECIST(p, true);
    return { patient: `P${idx + 1}`, expected: p.category, computed: r.category, match: r.category === p.category };
});

console.log('\nORIGINAL:');
summaryOrig.forEach(r => {
    const status = r.match ? '✓' : '✗';
    console.log(`  ${status} ${r.patient}: Expected ${r.expected}, Got ${r.computed}`);
});
const origCorrect = summaryOrig.filter(r => r.match).length;
console.log(`  Score: ${origCorrect}/4 correct`);

console.log('\nFIXED:');
summaryFixed.forEach(r => {
    const status = r.match ? '✓' : '✗';
    console.log(`  ${status} ${r.patient}: Expected ${r.expected}, Got ${r.computed}`);
});
const fixedCorrect = summaryFixed.filter(r => r.match).length;
console.log(`  Score: ${fixedCorrect}/4 correct`);

console.log('\n' + (fixedCorrect === 4 ? '✓ ALL PATIENTS CORRECTLY CLASSIFIED WITH FIXED ALGORITHM' : '✗ ISSUES REMAIN'));
