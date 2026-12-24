import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { Layers, Milestone, ShieldCheck, BarChart3, AlertTriangle } from 'lucide-react';

const DashboardView = () => {
  const [morthData, setMorthData] = useState(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [sortBy, setSortBy] = useState('fatalities');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    axios.get('/api/dashboard/morth')
      .then(res => {
        setMorthData(res.data);
        setLoading(false);
      })
      .catch(err => {
        console.error('Failed to load MoRTH data', err);
        setLoading(false);
      });
  }, []);

  const rawStates = morthData?.states || [];

  const states = rawStates.map(s => ({
    name: s.state || s.state_name || 'Unknown',
    accidents: s.accidents_2024 ?? s.total_accidents ?? 0,
    fatalities: s.fatalities_2024 ?? s.total_fatalities ?? 0,
    fatalityRate: s.fatality_rate_pct ?? (s.total_accidents ? ((s.total_fatalities / s.total_accidents) * 100) : 0),
    rank: s.ranking_2024 ?? null
  }));

  const filteredStates = states.filter(s =>
    s.name.toLowerCase().includes(searchTerm.toLowerCase())
  );

  const sortedStates = [...filteredStates].sort((a, b) => {
    if (sortBy === 'fatalities') return b.fatalities - a.fatalities;
    if (sortBy === 'accidents') return b.accidents - a.accidents;
    if (sortBy === 'fatality_rate') return b.fatalityRate - a.fatalityRate;
    return 0;
  });

  return (
    <div style={{ padding: '24px', overflowY: 'auto', height: '100%', color: '#e2e8f0' }}>
      {/* HEADER */}
      <div style={{ marginBottom: '20px' }}>
        <h1 style={{ fontSize: '22px', fontWeight: '800', color: '#f8fafc', marginBottom: '6px' }}>
          National Safety & Corridor Intelligence Dashboard
        </h1>
        <p style={{ fontSize: '13px', color: '#94a3b8', lineHeight: '1.5' }}>
          Multi-scale road safety monitoring spanning official MoRTH 2024 national statistics, verified Indian highway chainage microdata, RTI police surveillance, and empirical methodology benchmarks.
        </p>
      </div>

      {/* METHODOLOGY DISTINCTION BANNER */}
      <div style={{
        background: 'rgba(15, 23, 42, 0.8)',
        border: '1px solid #334155',
        borderRadius: '10px',
        padding: '16px',
        marginBottom: '24px'
      }}>
        <div style={{ fontSize: '12px', fontWeight: '700', textTransform: 'uppercase', letterSpacing: '0.8px', color: '#38bdf8', marginBottom: '12px' }}>
          Data Integrity & Methodology Boundaries
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '12px' }}>
          <div style={{ background: '#1e293b', padding: '12px', borderRadius: '8px', borderLeft: '4px solid #38bdf8' }}>
            <div style={{ fontWeight: '700', fontSize: '13px', color: '#f8fafc', marginBottom: '4px', display: 'flex', alignItems: 'center' }}>
              <Layers size={14} style={{ marginRight: '6px' }} /> US Accidents Surface
            </div>
            <div style={{ fontSize: '11px', color: '#94a3b8', lineHeight: '1.4' }}>
              <b>Methodology Benchmark:</b> 500,000 clean pre-crash records (2016–2023) with real GPS coords. Powers 2D KDE spatial density, Random Forest severity classification, and TreeSHAP explainability.
            </div>
          </div>

          <div style={{ background: '#1e293b', padding: '12px', borderRadius: '8px', borderLeft: '4px solid #f59e0b' }}>
            <div style={{ fontWeight: '700', fontSize: '13px', color: '#f8fafc', marginBottom: '4px', display: 'flex', alignItems: 'center' }}>
              <Milestone size={14} style={{ marginRight: '6px' }} /> Indian Concession Corridors
            </div>
            <div style={{ fontSize: '11px', color: '#94a3b8', lineHeight: '1.4' }}>
              <b>Real Highway Microdata:</b> 3,250 verified crashes on NH-9 & NH-2. Chainage-only; displayed on 1D linear strip-map with <i>zero fake geographic coordinates</i>. Top 10% segments capture 25.0% of later crashes.
            </div>
          </div>

          <div style={{ background: '#1e293b', padding: '12px', borderRadius: '8px', borderLeft: '4px solid #ef4444' }}>
            <div style={{ fontWeight: '700', fontSize: '13px', color: '#f8fafc', marginBottom: '4px', display: 'flex', alignItems: 'center' }}>
              <ShieldCheck size={14} style={{ marginRight: '6px' }} /> Maharashtra RTI Surveillance
            </div>
            <div style={{ fontSize: '11px', color: '#94a3b8', lineHeight: '1.4' }}>
              <b>Official Police Disclosure:</b> 47 high-fatality black spots on NH-52 (2023–2025) with surveyed coordinates. Audited via exact multinomial FDR tests (q=0.10).
            </div>
          </div>

          <div style={{ background: '#1e293b', padding: '12px', borderRadius: '8px', borderLeft: '4px solid #10b981' }}>
            <div style={{ fontWeight: '700', fontSize: '13px', color: '#f8fafc', marginBottom: '4px', display: 'flex', alignItems: 'center' }}>
              <BarChart3 size={14} style={{ marginRight: '6px' }} /> MoRTH 2024 Aggregates
            </div>
            <div style={{ fontSize: '11px', color: '#94a3b8', lineHeight: '1.4' }}>
              <b>Official National Benchmarks:</b> {morthData?.national_total_accidents ? `${morthData.national_total_accidents.toLocaleString()} crashes and ${morthData.national_total_fatalities.toLocaleString()} fatalities` : 'MoRTH 2024 annual totals'} across 36 States/UTs (state-sum reconciles exactly with official All-India total).
            </div>
          </div>
        </div>

        <div style={{ marginTop: '12px', fontSize: '11px', color: '#e2e8f0', background: 'rgba(239, 68, 68, 0.1)', border: '1px solid rgba(239, 68, 68, 0.3)', padding: '8px 12px', borderRadius: '6px', display: 'flex', alignItems: 'center' }}>
          <AlertTriangle size={14} style={{ marginRight: '6px', flexShrink: 0 }} /> <span><b>Quarantine Policy:</b> Synthetic datasets (<code>indian_roads_dataset.csv</code> and <code>accident_prediction_india.csv</code>) are strictly isolated and never used for metrics or claims.</span>
        </div>
      </div>

      {/* KPI METRIC CARDS */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '14px', marginBottom: '24px' }}>
        <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '14px' }}>
          <div style={{ fontSize: '11px', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.6px' }}>Total Indian Crashes (2024)</div>
          <div style={{ fontSize: '24px', fontWeight: '800', color: '#f8fafc', marginTop: '4px' }}>
            {morthData?.national_total_accidents ? morthData.national_total_accidents.toLocaleString() : '...'}
          </div>
          <div style={{ fontSize: '11px', color: '#38bdf8', marginTop: '4px' }}>MoRTH Official Annual Report (36 States/UTs)</div>
        </div>

        <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '14px' }}>
          <div style={{ fontSize: '11px', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.6px' }}>Total Road Fatalities (2024)</div>
          <div style={{ fontSize: '24px', fontWeight: '800', color: '#ef4444', marginTop: '4px' }}>
            {morthData?.national_total_fatalities ? morthData.national_total_fatalities.toLocaleString() : '...'}
          </div>
          <div style={{ fontSize: '11px', color: '#f87171', marginTop: '4px' }}>36.33% National Fatality Rate</div>
        </div>

        <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '14px' }}>
          <div style={{ fontSize: '11px', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.6px' }}>Vulnerable Road Users (VRU)</div>
          <div style={{ fontSize: '24px', fontWeight: '800', color: '#f59e0b', marginTop: '4px' }}>
            69.1%
          </div>
          <div style={{ fontSize: '11px', color: '#fbbf24', marginTop: '4px' }}>46.2% 2W | 20.6% Ped | 2.3% Cycle</div>
        </div>

        <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '14px' }}>
          <div style={{ fontSize: '11px', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.6px' }}>RTI Monitored Black Spots</div>
          <div style={{ fontSize: '24px', fontWeight: '800', color: '#10b981', marginTop: '4px' }}>
            47 Sites
          </div>
          <div style={{ fontSize: '11px', color: '#34d399', marginTop: '4px' }}>NH-52 Maharashtra Corridor</div>
        </div>
      </div>

      {/* MORTH 2024 STATE TABLE SECTION */}
      <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '10px', padding: '18px', marginBottom: '24px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '14px' }}>
          <div>
            <h2 style={{ fontSize: '16px', fontWeight: '700', color: '#f8fafc' }}>
              MoRTH 2024 State & Union Territory Breakdown
            </h2>
            <div style={{ fontSize: '12px', color: '#94a3b8' }}>
              Showing {sortedStates.length} reporting states and union territories (Source: data/morth)
            </div>
          </div>

          <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
            <input
              type="text"
              placeholder="Search state..."
              value={searchTerm}
              onChange={e => setSearchTerm(e.target.value)}
              style={{
                background: '#0f172a',
                border: '1px solid #334155',
                color: '#f8fafc',
                padding: '6px 12px',
                borderRadius: '6px',
                fontSize: '12px',
                outline: 'none',
                minWidth: '160px'
              }}
            />

            <select
              value={sortBy}
              onChange={e => setSortBy(e.target.value)}
              style={{
                background: '#0f172a',
                border: '1px solid #334155',
                color: '#f8fafc',
                padding: '6px 10px',
                borderRadius: '6px',
                fontSize: '12px',
                outline: 'none'
              }}
            >
              <option value="fatalities">Sort by Fatalities</option>
              <option value="accidents">Sort by Total Crashes</option>
              <option value="fatality_rate">Sort by Fatality Rate</option>
            </select>
          </div>
        </div>

        {loading ? (
          <div style={{ textAlign: 'center', padding: '30px', color: '#94a3b8' }}>Loading MoRTH data...</div>
        ) : (
          <div style={{ overflowX: 'auto', maxHeight: '420px' }}>
            <table className="morth-states-table" style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px', textAlign: 'left' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid #334155', color: '#94a3b8', textTransform: 'uppercase', fontSize: '10px', letterSpacing: '0.6px' }}>
                  <th style={{ padding: '8px 12px' }}>State / UT</th>
                  <th style={{ padding: '8px 12px', textAlign: 'right' }}>Total Accidents</th>
                  <th style={{ padding: '8px 12px', textAlign: 'right' }}>Total Fatalities</th>
                  <th style={{ padding: '8px 12px', textAlign: 'right' }}>Fatality Rate</th>
                </tr>
              </thead>
              <tbody>
                {sortedStates.map((st, i) => {
                  const rateStr = typeof st.fatalityRate === 'number' ? st.fatalityRate.toFixed(1) : st.fatalityRate;
                  return (
                    <tr
                      key={st.name || i}
                      style={{
                        borderBottom: '1px solid #334155',
                        background: i % 2 === 0 ? 'rgba(15, 23, 42, 0.4)' : 'transparent',
                        transition: 'background 0.15s'
                      }}
                    >
                      <td style={{ padding: '8px 12px', fontWeight: '600', color: '#f8fafc' }} className="state-name-cell">
                        {st.name}
                      </td>
                      <td style={{ padding: '8px 12px', textAlign: 'right', fontFamily: 'monospace', color: '#cbd5e1' }}>
                        {st.accidents.toLocaleString()}
                      </td>
                      <td style={{ padding: '8px 12px', textAlign: 'right', fontFamily: 'monospace', color: '#f87171', fontWeight: '600' }}>
                        {st.fatalities.toLocaleString()}
                      </td>
                      <td style={{ padding: '8px 12px', textAlign: 'right', fontFamily: 'monospace', color: st.fatalityRate > 40 ? '#ef4444' : '#e2e8f0' }}>
                        {rateStr}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* FOOTNOTE */}
      <div style={{ fontSize: '11px', color: '#64748b', fontStyle: 'italic', borderTop: '1px solid #1e293b', paddingTop: '12px' }}>
        Official Documentation Reference: Ministry of Road Transport and Highways (MoRTH), Transport Research Wing, "Road Accidents in India 2024". State statistics represent official administrative returns.
      </div>
    </div>
  );
};

export default DashboardView;
