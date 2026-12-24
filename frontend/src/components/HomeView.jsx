import React, { useState } from 'react';
import {
  ShieldCheck,
  Navigation,
  Flame,
  Cpu,
  Database,
  ArrowRight,
  AlertTriangle,
  CheckCircle2,
  Layers,
  MapPin,
  Play,
  Activity,
  FileText,
  Compass,
  X,
  ChevronRight,
  ChevronLeft
} from 'lucide-react';

const HomeView = ({ onSelectView, onTriggerDemo, meta }) => {
  const [guidedDemoOpen, setGuidedDemoOpen] = useState(false);
  const [guideStep, setGuideStep] = useState(0);

  const stats = meta?.stats || {};
  const usRows = stats.us_accidents_records ? `${(stats.us_accidents_records / 1000).toFixed(0)}k` : '500k';
  const rtiSites = stats.nh52_blackspot_sites || 47;
  const hriCells = stats.hri_concentration_cells ? `${(stats.hri_concentration_cells / 1000).toFixed(1)}k` : '11.9k';
  const kdeCells = stats.kde_spatial_density_cells ? `${(stats.kde_spatial_density_cells / 1000).toFixed(1)}k` : '11.9k';

  const GUIDED_STEPS = [
    {
      title: 'Step 1: Multi-Scale Problem & Data Hygiene',
      description: `RoadSafe bridges macro-level national accident surveillance (MoRTH 2024: ${stats.morth_national_accidents ? stats.morth_national_accidents.toLocaleString() : '487,707'} crashes, ${stats.morth_national_fatalities ? stats.morth_national_fatalities.toLocaleString() : '177,175'} deaths across 36 States/UTs) and micro-level route safety. It rigorously isolates methodology benchmarks (US 500k clean pre-crash records) from real Indian highway microdata (NH-9 and NH-2 3,250 concession crashes) and civic surveillance (47 Maharashtra Police RTI sites on NH-52). All synthetic web artifacts are quarantined in data/rejected/.`,
      actionLabel: 'Next: 2D Spatial KDE Surface',
      onAction: () => setGuideStep(1)
    },
    {
      title: 'Step 2: GIS Spatial Surface & Haversine KDE',
      description: 'Instead of count grids masquerading as KDE, RoadSafe implements true sklearn.neighbors.KernelDensity with haversine metric on radian coordinates. A 5.0 km hotspot cluster bandwidth resolves local roadway crash density, while an optional 350.0 km regional context bandwidth provides smooth macro coverage. Indian concession microdata is strictly rendered on 1D linear chainage strip-maps with zero fake geographic coordinates.',
      actionLabel: 'Next: Pre-Crash ML Model & Platt Calibration',
      onAction: () => setGuideStep(2)
    },
    {
      title: 'Step 3: Pre-Crash Model & Platt Probability Calibration',
      description: 'The authoritative Random Forest model (100 trees, max_depth=12, min_samples_leaf=50, balanced) predicts Severity == 4 (traffic delay impact proxy) strictly from 22 pre-crash physical variables. Lat/Lng and Month are eliminated to prevent spatial memorization and collection drift. Evaluated under Spatial State GroupKFold (ROC-AUC 61.8%) and Temporal Holdout (ROC-AUC 61.55%, Lift@5% 2.09x). Calibrated Brier 0.0223 vs constant prior 0.0215 under temporal prevalence drift; Calibrated ECE 0.0170.',
      actionLabel: 'Next: Live Route Inference & Fail-Closed Guardrails',
      onAction: () => setGuideStep(3)
    },
    {
      title: 'Step 4: Live Route Risk Inference & Fail-Closed Guardrails',
      description: 'During route evaluation, waypoints query prototype placeholder features on 3 demo corridors; real OSM extraction is future work (traffic signals, crossings, junctions, stops). Segment colour is driven strictly by Platt-calibrated probability binned into empirical training quantiles (Tau50, Tau80, Tau95). Unsupported domains outside data coverage fail closed without guessing.',
      actionLabel: 'Launch Supported Corridor Demo (LA → Las Vegas)',
      onAction: () => {
        setGuidedDemoOpen(false);
        onTriggerDemo('us_supported');
      }
    }
  ];

  return (
    <div style={{ padding: '28px', maxWidth: '1280px', margin: '0 auto', color: '#f8fafc', overflowY: 'auto', height: '100%' }}>
      {/* HERO SECTION */}
      <div style={{
        background: 'linear-gradient(135deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.95) 100%)',
        border: '1px solid #334155',
        borderRadius: '14px',
        padding: '32px',
        marginBottom: '28px',
        boxShadow: '0 10px 25px -5px rgba(0, 0, 0, 0.3)'
      }}>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', background: 'rgba(56, 189, 248, 0.12)', border: '1px solid rgba(56, 189, 248, 0.3)', padding: '6px 12px', borderRadius: '20px', fontSize: '12px', color: '#38bdf8', fontWeight: '600', marginBottom: '16px' }}>
          <ShieldCheck size={16} />
          B.Tech IT Major Project · Autonomous Spatial Safety Intelligence
        </div>
        <h1 style={{ fontSize: '32px', fontWeight: '800', letterSpacing: '-0.5px', marginBottom: '12px', color: '#ffffff' }}>
          RoadSafe: Explainable Spatial-Temporal Route Safety System
        </h1>
        <p style={{ fontSize: '15px', color: '#94a3b8', lineHeight: '1.6', maxWidth: '880px', marginBottom: '24px' }}>
          Bridging macro-level national accident surveillance and micro-level route safety. Built on strict GIS spatial analysis (2D Haversine KDE with cross-validated bandwidth), pre-crash physical Random Forest modeling, Platt sigmoid calibration, and honest empirical validation.
        </p>

        {/* HERO QUICK METRICS */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '14px', marginBottom: '24px' }}>
          <div style={{ background: 'rgba(15, 23, 42, 0.6)', border: '1px solid #334155', borderRadius: '8px', padding: '12px 16px' }}>
            <div style={{ fontSize: '11px', color: '#94a3b8', textTransform: 'uppercase' }}>US Methodology Dataset</div>
            <div style={{ fontSize: '22px', fontWeight: '800', color: '#38bdf8', marginTop: '2px' }}>{usRows} Rows</div>
            <div style={{ fontSize: '10px', color: '#64748b' }}>Real coords (2016–23)</div>
          </div>
          <div style={{ background: 'rgba(15, 23, 42, 0.6)', border: '1px solid #334155', borderRadius: '8px', padding: '12px 16px' }}>
            <div style={{ fontSize: '11px', color: '#94a3b8', textTransform: 'uppercase' }}>Spatial KDE Surface</div>
            <div style={{ fontSize: '22px', fontWeight: '800', color: '#10b981', marginTop: '2px' }}>{kdeCells} Cells</div>
            <div style={{ fontSize: '10px', color: '#64748b' }}>350 km regional / 5 km hotspot</div>
          </div>
          <div style={{ background: 'rgba(15, 23, 42, 0.6)', border: '1px solid #334155', borderRadius: '8px', padding: '12px 16px' }}>
            <div style={{ fontSize: '11px', color: '#94a3b8', textTransform: 'uppercase' }}>Indian Concession Crashes</div>
            <div style={{ fontSize: '22px', fontWeight: '800', color: '#f59e0b', marginTop: '2px' }}>3,250 Crashes</div>
            <div style={{ fontSize: '10px', color: '#64748b' }}>NH-9 & NH-2 Linear Strip</div>
          </div>
          <div style={{ background: 'rgba(15, 23, 42, 0.6)', border: '1px solid #334155', borderRadius: '8px', padding: '12px 16px' }}>
            <div style={{ fontSize: '11px', color: '#94a3b8', textTransform: 'uppercase' }}>RTI Monitored Sites</div>
            <div style={{ fontSize: '22px', fontWeight: '800', color: '#ec4899', marginTop: '2px' }}>{rtiSites} Sites</div>
            <div style={{ fontSize: '10px', color: '#64748b' }}>NH-52 Police records</div>
          </div>
        </div>

        {/* GUIDED DEMO & ONE-CLICK ACTIONS (S9) */}
        <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
          <button
            onClick={() => setGuidedDemoOpen(true)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '8px',
              background: 'linear-gradient(135deg, #10b981, #059669)',
              color: '#ffffff',
              border: 'none',
              padding: '10px 18px',
              borderRadius: '8px',
              fontWeight: '700',
              fontSize: '13px',
              cursor: 'pointer',
              boxShadow: '0 4px 12px rgba(16, 185, 129, 0.3)'
            }}
          >
            <Compass size={16} /> Guided Demo
          </button>
          <button
            onClick={() => onTriggerDemo('us_supported')}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '8px',
              background: '#2563eb',
              color: '#ffffff',
              border: 'none',
              padding: '10px 18px',
              borderRadius: '8px',
              fontWeight: '600',
              fontSize: '13px',
              cursor: 'pointer',
              transition: 'background 0.2s'
            }}
          >
            <Play size={15} /> 1-Click Demo: Supported Corridor (LA → Las Vegas)
          </button>
          <button
            onClick={() => onTriggerDemo('fail_closed')}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '8px',
              background: '#334155',
              color: '#e2e8f0',
              border: '1px solid #475569',
              padding: '10px 18px',
              borderRadius: '8px',
              fontWeight: '600',
              fontSize: '13px',
              cursor: 'pointer'
            }}
          >
            <AlertTriangle size={15} color="#f59e0b" /> Demo: Fail-Closed Protection (Paris → Berlin)
          </button>
          <button
            onClick={() => onTriggerDemo('india_corridor')}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '8px',
              background: '#1e293b',
              color: '#38bdf8',
              border: '1px solid #38bdf8',
              padding: '10px 18px',
              borderRadius: '8px',
              fontWeight: '600',
              fontSize: '13px',
              cursor: 'pointer'
            }}
          >
            <MapPin size={15} /> Demo: RTI Police Surveillance (Dhule → Shirpur)
          </button>
        </div>
      </div>

      {/* GUIDED DEMO MODAL POPUP */}
      {guidedDemoOpen && (
        <div style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          background: 'rgba(15, 23, 42, 0.85)',
          backdropFilter: 'blur(4px)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 9999,
          padding: '20px'
        }}>
          <div style={{
            background: '#1e293b',
            border: '1px solid #38bdf8',
            borderRadius: '12px',
            maxWidth: '640px',
            width: '100%',
            padding: '24px',
            boxShadow: '0 20px 40px rgba(0, 0, 0, 0.5)',
            position: 'relative'
          }}>
            <button
              onClick={() => setGuidedDemoOpen(false)}
              style={{
                position: 'absolute',
                top: '16px',
                right: '16px',
                background: 'transparent',
                border: 'none',
                color: '#94a3b8',
                cursor: 'pointer'
              }}
            >
              <X size={20} />
            </button>

            <div style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', color: '#38bdf8', fontSize: '11px', fontWeight: '700', textTransform: 'uppercase', marginBottom: '8px' }}>
              <Compass size={14} /> Guided Interactive Walkthrough · Step {guideStep + 1} of 4
            </div>

            <h2 style={{ fontSize: '18px', fontWeight: '800', color: '#f8fafc', marginBottom: '12px' }}>
              {GUIDED_STEPS[guideStep].title}
            </h2>

            <p style={{ fontSize: '13px', color: '#cbd5e1', lineHeight: '1.6', marginBottom: '24px' }}>
              {GUIDED_STEPS[guideStep].description}
            </p>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <button
                disabled={guideStep === 0}
                onClick={() => setGuideStep(prev => Math.max(0, prev - 1))}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  background: 'transparent',
                  border: '1px solid #475569',
                  color: guideStep === 0 ? '#475569' : '#cbd5e1',
                  padding: '8px 14px',
                  borderRadius: '6px',
                  fontSize: '12px',
                  cursor: guideStep === 0 ? 'not-allowed' : 'pointer'
                }}
              >
                <ChevronLeft size={14} /> Previous
              </button>

              <button
                onClick={GUIDED_STEPS[guideStep].onAction}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  background: '#2563eb',
                  color: '#ffffff',
                  border: 'none',
                  padding: '8px 16px',
                  borderRadius: '6px',
                  fontWeight: '700',
                  fontSize: '12px',
                  cursor: 'pointer'
                }}
              >
                {GUIDED_STEPS[guideStep].actionLabel} <ChevronRight size={14} />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 4-STEP METHODOLOGY PIPELINE */}
      <div style={{ marginBottom: '32px' }}>
        <h2 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Layers size={18} color="#38bdf8" /> 4-Step Analytical Engineering Pipeline
        </h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: '16px' }}>
          <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '18px' }}>
            <div style={{ fontSize: '11px', color: '#38bdf8', fontWeight: '700', textTransform: 'uppercase' }}>Step 1 · Data Audit</div>
            <h3 style={{ fontSize: '15px', fontWeight: '700', color: '#f8fafc', margin: '6px 0 8px 0' }}>Data Provenance & Hygiene</h3>
            <p style={{ fontSize: '12px', color: '#94a3b8', lineHeight: '1.5' }}>
              Quarantines synthetic datasets (20k rows with uniform hours; 10k noise). Purges corrupt chainage records (quarantine ledger enforced). Strictly prohibits fake geographic coordinates for Indian concession microdata.
            </p>
          </div>

          <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '18px' }}>
            <div style={{ fontSize: '11px', color: '#10b981', fontWeight: '700', textTransform: 'uppercase' }}>Step 2 · Spatial GIS</div>
            <h3 style={{ fontSize: '15px', fontWeight: '700', color: '#f8fafc', margin: '6px 0 8px 0' }}>Real Kernel Density Estimation</h3>
            <p style={{ fontSize: '12px', color: '#94a3b8', lineHeight: '1.5' }}>
              True <code>sklearn.neighbors.KernelDensity(haversine)</code> with 5.0 km hotspot bandwidth and 350.0 km regional context. 1D linear chainage KDE for NH-9 & NH-2. Fatality-weighted KDE for NH-52 RTI sites.
            </p>
          </div>

          <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '18px' }}>
            <div style={{ fontSize: '11px', color: '#f59e0b', fontWeight: '700', textTransform: 'uppercase' }}>Step 3 · Machine Learning</div>
            <h3 style={{ fontSize: '15px', fontWeight: '700', color: '#f8fafc', margin: '6px 0 8px 0' }}>Pre-Crash Severity Model</h3>
            <p style={{ fontSize: '12px', color: '#94a3b8', lineHeight: '1.5' }}>
              Authoritative Random Forest trained on 500,000 rows. Target: <code>Severity == 4</code> (traffic disruption proxy). Strictly omits lat/lng and month to prevent memorization and collection drift. Validated via Spatial State and Temporal holdouts.
            </p>
          </div>

          <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '18px' }}>
            <div style={{ fontSize: '11px', color: '#ec4899', fontWeight: '700', textTransform: 'uppercase' }}>Step 4 · Operational UI</div>
            <h3 style={{ fontSize: '15px', fontWeight: '700', color: '#f8fafc', margin: '6px 0 8px 0' }}>Route Safety Intelligence</h3>
            <p style={{ fontSize: '12px', color: '#94a3b8', lineHeight: '1.5' }}>
              Prototype placeholder features on 3 demo corridors; real OSM extraction is future work (signals, crossings, stops). Segment colour driven strictly by Platt-calibrated probability binned by empirical quantile thresholds (p50, p80, p95). Local TreeSHAP plain-language factor explanations.
            </p>
          </div>
        </div>
      </div>

      {/* OBJECTIVES TO VERIFIED EVIDENCE MAP */}
      <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '12px', padding: '22px', marginBottom: '32px' }}>
        <h2 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '14px', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Activity size={18} color="#10b981" /> Objectives-to-Verified Evidence Map
        </h2>
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px', textAlign: 'left' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid #334155', color: '#94a3b8' }}>
                <th style={{ padding: '8px 12px' }}>Objective</th>
                <th style={{ padding: '8px 12px' }}>Requirement & Limitations</th>
                <th style={{ padding: '8px 12px' }}>Honest Empirical Metric</th>
                <th style={{ padding: '8px 12px' }}>Evidence Artifact / Test</th>
              </tr>
            </thead>
            <tbody>
              <tr style={{ borderBottom: '1px solid rgba(51, 65, 85, 0.4)' }}>
                <td style={{ padding: '10px 12px', fontWeight: '700', color: '#38bdf8' }}>O1: Spatial KDE</td>
                <td style={{ padding: '10px 12px' }}>2D haversine KDE; 1D linear chainage KDE for Indian corridors; NH-52 RTI site density</td>
                <td style={{ padding: '10px 12px', color: '#cbd5e1', fontFamily: 'monospace' }}>CV Log-Likelihood -1.46 (50km) / +1.12 (350km); 5.0 km Hotspot KDE; 1D KDE 0.50km</td>
                <td style={{ padding: '10px 12px' }}>
                  <code style={{ fontSize: '11px', color: '#38bdf8' }}>results/kde_bandwidth_selection.json</code>
                </td>
              </tr>
              <tr style={{ borderBottom: '1px solid rgba(51, 65, 85, 0.4)' }}>
                <td style={{ padding: '10px 12px', fontWeight: '700', color: '#38bdf8' }}>O2: Severity ML</td>
                <td style={{ padding: '10px 12px' }}>22 pre-crash features only (no lat/lng/month); Spatial State + Temporal holdouts; baseline models</td>
                <td style={{ padding: '10px 12px', color: '#cbd5e1', fontFamily: 'monospace' }}>Spatial State AUC 0.618 (vs LR 0.609); Temporal Holdout AUC 0.6155, Lift@5% 2.09x</td>
                <td style={{ padding: '10px 12px' }}>
                  <code style={{ fontSize: '11px', color: '#10b981' }}>results/final_model_metrics.json</code>
                </td>
              </tr>
              <tr style={{ borderBottom: '1px solid rgba(51, 65, 85, 0.4)' }}>
                <td style={{ padding: '10px 12px', fontWeight: '700', color: '#38bdf8' }}>O3: TreeSHAP</td>
                <td style={{ padding: '10px 12px' }}>Global & local TreeSHAP on physical variables without coordinate memorization</td>
                <td style={{ padding: '10px 12px', color: '#cbd5e1', fontFamily: 'monospace' }}>Top physical drivers: IsNight (|SHAP|=0.043), Temperature, Hour, Crossing, Signal</td>
                <td style={{ padding: '10px 12px' }}>
                  <code style={{ fontSize: '11px', color: '#f59e0b' }}>results/shap_importance.csv</code>
                </td>
              </tr>
              <tr style={{ borderBottom: '1px solid rgba(51, 65, 85, 0.4)' }}>
                <td style={{ padding: '10px 12px', fontWeight: '700', color: '#38bdf8' }}>R1-R3: Route Risk</td>
                <td style={{ padding: '10px 12px' }}>OSM infrastructure extraction, calibrated prob coloring, fail-closed handling</td>
                <td style={{ padding: '10px 12px', color: '#cbd5e1', fontFamily: 'monospace' }}>Segment colour = Platt probability; fail-closed on unsupported regions</td>
                <td style={{ padding: '10px 12px' }}>
                  <code style={{ fontSize: '11px', color: '#a855f7' }}>tests/test_audit_integrity.py</code>
                </td>
              </tr>
              <tr>
                <td style={{ padding: '10px 12px', fontWeight: '700', color: '#38bdf8' }}>R4: Decision Support</td>
                <td style={{ padding: '10px 12px' }}>Ranked locations needing investigation with uncertainty & CSV export</td>
                <td style={{ padding: '10px 12px', color: '#cbd5e1', fontFamily: 'monospace' }}>47 NH-52 RTI sites ranked with exact Garwood 95% Poisson CIs & countermeasures</td>
                <td style={{ padding: '10px 12px' }}>
                  <a href="/api/monitoring/investigations?format=csv" style={{ fontSize: '11px', color: '#38bdf8', textDecoration: 'underline' }}>Download CSV Report</a>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* VIEW NAVIGATION CARDS */}
      <h2 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '14px' }}>Explore the System</h2>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '14px' }}>
        <button
          onClick={() => onSelectView('route')}
          style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '16px', textAlign: 'left', cursor: 'pointer', transition: 'transform 0.15s, border-color 0.15s' }}
        >
          <div style={{ color: '#38bdf8', marginBottom: '8px' }}><Navigation size={22} /></div>
          <div style={{ fontSize: '14px', fontWeight: '700', color: '#f8fafc' }}>Route Explorer</div>
          <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '4px' }}>Interactive route risk assessment, placeholder corridor features, and TreeSHAP explanations.</div>
        </button>

        <button
          onClick={() => onSelectView('hotspots')}
          style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '16px', textAlign: 'left', cursor: 'pointer' }}
        >
          <div style={{ color: '#f59e0b', marginBottom: '8px' }}><Flame size={22} /></div>
          <div style={{ fontSize: '14px', fontWeight: '700', color: '#f8fafc' }}>Hotspot Analytics</div>
          <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '4px' }}>2D spatial KDE continuous density raster, 1D Indian chainage strip, and RTI surveillance.</div>
        </button>

        <button
          onClick={() => onSelectView('mleval')}
          style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '16px', textAlign: 'left', cursor: 'pointer' }}
        >
          <div style={{ color: '#10b981', marginBottom: '8px' }}><Cpu size={22} /></div>
          <div style={{ fontSize: '14px', fontWeight: '700', color: '#f8fafc' }}>ML Evaluation</div>
          <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '4px' }}>Spatial and temporal validation matrices, Platt calibration ECE, and TreeSHAP importances.</div>
        </button>

        <button
          onClick={() => onSelectView('provenance')}
          style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '16px', textAlign: 'left', cursor: 'pointer' }}
        >
          <div style={{ color: '#a855f7', marginBottom: '8px' }}><Database size={22} /></div>
          <div style={{ fontSize: '14px', fontWeight: '700', color: '#f8fafc' }}>Data Provenance</div>
          <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '4px' }}>Authoritative dataset ledgers, row counts, and quarantined synthetic datasets.</div>
        </button>
      </div>
    </div>
  );
};

export default HomeView;
