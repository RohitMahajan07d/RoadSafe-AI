import React, { useEffect, useState } from 'react';
import axios from 'axios';

const FactorsPanel = () => {
  const [national, setNational] = useState(null);
  const [rti, setRti] = useState(null);
  const [highwayRecords, setHighwayRecords] = useState(null);
  const [evidence, setEvidence] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      axios.get('/api/dashboard/national').catch(() => ({ data: null })),
      axios.get('/api/dashboard/rti').catch(() => ({ data: null })),
      axios.get('/api/dashboard/highway-records').catch(() => ({ data: null })),
      axios.get('/api/dashboard/evidence').catch(() => ({ data: null })),
    ]).then(([natRes, rtiRes, hwRes, evRes]) => {
      if (natRes.data) setNational(natRes.data);
      if (rtiRes.data) setRti(rtiRes.data);
      if (hwRes.data) setHighwayRecords(hwRes.data);
      if (evRes.data) setEvidence(evRes.data);
      setLoading(false);
    }).catch(() => setLoading(false));
  }, []);

  if (loading) {
    return <div style={{ padding: '20px', color: '#94a3b8' }}>Loading analytical dashboards...</div>;
  }

  return (
    <div className="factors-panel">
      {/* 1. NATIONAL SCALE EMPIRICAL EVIDENCE */}
      <p className="section-title">Empirical Crash Concentration (US Surface)</p>
      {national && (
        <>
          <div className="india-crisis-grid">
            <div className="crisis-card">
              <span className="crisis-num">{(national.total_crashes / 1000000).toFixed(1)}M</span>
              <span className="crisis-label">Total Crashes</span>
            </div>
            <div className="crisis-card">
              <span className="crisis-num">{national.total_high_impact?.toLocaleString()}</span>
              <span className="crisis-label">Impact 4 Crashes</span>
            </div>
            <div className="crisis-card">
              <span className="crisis-num">{(national.high_impact_rate * 100).toFixed(2)}%</span>
              <span className="crisis-label">Impact 4 Rate</span>
            </div>
            <div className="crisis-card">
              <span className="crisis-num">0.873</span>
              <span className="crisis-label">Spatial Persistence ρ</span>
            </div>
          </div>
          <div className="crisis-source" style={{ marginBottom: '16px' }}>
            Data: US_Accidents_March23 (2016–2023) · 49 States Audited · 27 Collection-Drift States Flagged
          </div>
        </>
      )}

      {/* 2. MAHARASHTRA POLICE RTI SURVEILLANCE */}
      <p className="section-title">Maharashtra Police RTI Surveillance (NH-52)</p>
      {rti && (
        <div style={{ background: 'rgba(30, 41, 59, 0.5)', padding: '12px', borderRadius: '8px', marginBottom: '16px', border: '1px solid #334155' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px', fontSize: '13px' }}>
            <span><b>47 Monitored Sites</b> (Dhule to Osmanabad)</span>
            <span style={{ color: '#38bdf8', fontWeight: '600' }}>3-Year Total: {rti.total_fatalities_3yr} Deaths</span>
          </div>
          <div style={{ fontSize: '11px', color: '#94a3b8', lineHeight: '1.5' }}>
            Garwood Poisson 95% CI: [{rti.fatalities_poisson_ci_95?.[0]}–{rti.fatalities_poisson_ci_95?.[1]}] fatalities.
            Exact conditional multinomial trend test (pooled p={rti.pooled_trend_test?.exact_two_sided_p_value}):
            <b> {rti.pooled_trend_test?.benjamini_hochberg_status}</b>.
          </div>
        </div>
      )}

      {/* 3. INDIAN CONCESSION MICRODATA */}
      <p className="section-title">Indian Concession Microdata Provenance</p>
      {highwayRecords && (
        <div style={{ background: 'rgba(30, 41, 59, 0.5)', padding: '12px', borderRadius: '8px', marginBottom: '16px', border: '1px solid #334155' }}>
          <div style={{ fontSize: '12px', fontWeight: '600', color: '#f8fafc', marginBottom: '4px' }}>
            {highwayRecords.provenance}
          </div>
          <div style={{ fontSize: '11px', color: '#94a3b8', marginBottom: '8px' }}>
            Authors: {highwayRecords.authors}
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', fontSize: '11px', color: '#cbd5e1' }}>
            <div style={{ background: '#0f172a', padding: '6px 8px', borderRadius: '4px' }}>
              <b>PSRDCL (NH-9)</b>: km 144.4–249.0<br/>
              Records: {highwayRecords.corridors?.PS?.records_count} (Maharashtra)
            </div>
            <div style={{ background: '#0f172a', padding: '6px 8px', borderRadius: '4px' }}>
              <b>BAEL (NH-2)</b>: km 398.24–521.12<br/>
              Records: {highwayRecords.corridors?.BAEL?.records_count} (Jharkhand/WB)
            </div>
          </div>
          <div style={{ fontSize: '10px', color: '#f59e0b', marginTop: '8px', fontStyle: 'italic' }}>
            ⚠️ {highwayRecords.map_policy}
          </div>
        </div>
      )}

      {/* 4. SCIENTIFIC EVIDENCE AUDIT */}
      <p className="section-title">Scientific & Engineering Governance</p>
      {evidence && (
        <div className="methodology-note" style={{ marginTop: '0px' }}>
          <b>Status: {evidence.status}</b>
          <ul style={{ margin: '8px 0 0 0', paddingLeft: '18px', fontSize: '11px', lineHeight: '1.5' }}>
            {evidence.methodological_guarantees?.map((g, i) => (
              <li key={i}>{g}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};

export default FactorsPanel;
