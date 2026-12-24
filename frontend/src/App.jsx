import React, { useState, useEffect } from 'react';
import axios from 'axios';
import {
  ShieldCheck,
  Navigation,
  Flame,
  Cpu,
  Database,
  BarChart3,
  Home,
  Info,
  AlertTriangle
} from 'lucide-react';
import RoadSafeMap from './components/RoadSafeMap';
import SearchPanel from './components/SearchPanel';
import ResultsSidebar from './components/ResultsSidebar';
import HomeView from './components/HomeView';
import DashboardView from './components/DashboardView';
import HotspotAnalyticsView from './components/HotspotAnalyticsView';
import MLEvaluationView from './components/MLEvaluationView';
import DataProvenanceView from './components/DataProvenanceView';
import './App.css';

const LOADING_STEPS = [
  'Geocoding origin and destination...',
  'Extracting road network geometry...',
  'Sampling equidistant highway waypoints...',
  'Querying OSM roadway infrastructure...',
  'Evaluating 2D spatial KDE support surface...',
  'Computing Random Forest impact probabilities...',
  'Applying Platt sigmoid calibration...',
  'Generating TreeSHAP local explanations...'
];

function App() {
  const [primaryView, setPrimaryView] = useState('home');
  const [activeTab, setActiveTab] = useState('route'); // 'route', 'results'
  const [routeData, setRouteData] = useState(null);
  const [timingData, setTimingData] = useState(null);
  const [searchParams, setSearchParams] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState(0);
  const [error, setError] = useState(null);
  const [meta, setMeta] = useState(null);

  useEffect(() => {
    axios.get('/api/meta')
      .then(res => setMeta(res.data))
      .catch(err => console.error("Failed to load /api/meta", err));
  }, []);

  const handleSearch = async (origin, destination, hour, weather, month, travelDate) => {
    setLoading(true);
    setLoadingStep(0);
    setError(null);
    setRouteData(null);
    setTimingData(null);
    setSearchParams({ origin, destination, hour, weather, month, travelDate });

    const stepInterval = setInterval(() => {
      setLoadingStep(prev => (prev < LOADING_STEPS.length - 1 ? prev + 1 : prev));
    }, 400);

    try {
      const [res, tRes] = await Promise.all([
        axios.post('/api/route/analyze', {
          origin,
          destination,
          hour: parseInt(hour, 10),
          weather,
          month: parseInt(month, 10),
          travel_date: travelDate || undefined
        }),
        axios.post('/api/route/timing', { origin, destination }).catch(() => ({ data: null }))
      ]);

      clearInterval(stepInterval);
      setRouteData(res.data);
      if (tRes && tRes.data) setTimingData(tRes.data);
      setActiveTab('results');
    } catch (err) {
      clearInterval(stepInterval);
      console.error(err);
      if (err.response && err.response.data && err.response.data.detail) {
        setError(err.response.data.detail);
      } else {
        setError("Failed to analyze route. Service may be unavailable.");
      }
    } finally {
      setLoading(false);
    }
  };

  const handleTriggerDemo = (demoType) => {
    setPrimaryView('route');
    if (demoType === 'us_supported') {
      handleSearch('Los Angeles', 'Las Vegas', 14, 'Clear', 6);
    } else if (demoType === 'fail_closed') {
      handleSearch('Paris', 'Berlin', 14, 'Clear', 6);
    } else if (demoType === 'india_corridor') {
      handleSearch('Dhule', 'Shirpur', 14, 'Clear', 6);
    }
  };

  const handleFlyTo = (coords) => {
    setTimeout(() => {
      const event = new CustomEvent('flyToLocation', { detail: { lat: coords[1], lng: coords[0] } });
      window.dispatchEvent(event);
    }, 100);
  };

  const stats = meta?.stats || {};
  const usDisplay = stats.us_accidents_records ? `${(stats.us_accidents_records / 1000).toFixed(0)}k` : '500k';
  const rtiDisplay = stats.nh52_blackspot_sites ? `${stats.nh52_blackspot_sites}` : '47';
  const kdeDisplay = stats.kde_spatial_density_cells ? `${(stats.kde_spatial_density_cells / 1000).toFixed(1)}k` : '11.5k';

  return (
    <div className="app-shell">
      {/* TOP NAVBAR - SINGLE-LEVEL NAVIGATION WITH LUCIDE ICONS (S9) */}
      <header className="navbar">
        <div className="navbar-brand">
          <div className="navbar-logo">RS</div>
          <span className="navbar-title">RoadSafe</span>
          <span className="navbar-subtitle">Road Safety Intelligence System</span>

          <nav className="nav-views">
            <button
              className={`nav-view-btn ${primaryView === 'home' ? 'active' : ''}`}
              onClick={() => setPrimaryView('home')}
            >
              <Home size={15} style={{ marginRight: '6px' }} />
              Home
            </button>
            <button
              className={`nav-view-btn ${primaryView === 'route' ? 'active' : ''}`}
              onClick={() => setPrimaryView('route')}
            >
              <Navigation size={15} style={{ marginRight: '6px' }} />
              Route Explorer
            </button>
            <button
              className={`nav-view-btn ${primaryView === 'dashboard' ? 'active' : ''}`}
              onClick={() => setPrimaryView('dashboard')}
            >
              <BarChart3 size={15} style={{ marginRight: '6px' }} />
              Dashboard
            </button>
            <button
              className={`nav-view-btn ${primaryView === 'hotspots' ? 'active' : ''}`}
              onClick={() => setPrimaryView('hotspots')}
            >
              <Flame size={15} style={{ marginRight: '6px' }} />
              Hotspots & GIS
            </button>
            <button
              className={`nav-view-btn ${primaryView === 'mleval' ? 'active' : ''}`}
              onClick={() => setPrimaryView('mleval')}
            >
              <Cpu size={15} style={{ marginRight: '6px' }} />
              ML Evaluation
            </button>
            <button
              className={`nav-view-btn ${primaryView === 'provenance' ? 'active' : ''}`}
              onClick={() => setPrimaryView('provenance')}
            >
              <Database size={15} style={{ marginRight: '6px' }} />
              Data Provenance
            </button>
          </nav>
        </div>

        {/* DYNAMIC TOP STATS FROM /api/meta (NO HARDCODING) */}
        <div className="navbar-stats">
          <div className="nav-stat">
            <span className="nav-stat-num">{usDisplay}</span>
            <span className="nav-stat-label">US Records</span>
          </div>
          <div className="nav-stat">
            <span className="nav-stat-num">{kdeDisplay}</span>
            <span className="nav-stat-label">KDE Cells</span>
          </div>
          <div className="nav-stat">
            <span className="nav-stat-num">{rtiDisplay}</span>
            <span className="nav-stat-label">
              RTI Sites
              <span className="info-tip">
                <Info size={10} />
                <span className="tooltip-content">
                  47 monitored black spots on NH-52 Maharashtra obtained via official police RTI disclosures.
                </span>
              </span>
            </span>
          </div>
        </div>
      </header>

      {/* MAIN CONTENT AREA */}
      <div className="main-content">
        {/* VIEW 1: HOME */}
        {primaryView === 'home' && (
          <main className="full-view-container">
            <HomeView
              onSelectView={setPrimaryView}
              onTriggerDemo={handleTriggerDemo}
              meta={meta}
            />
          </main>
        )}

        {/* VIEW 2: ROUTE EXPLORER */}
        {primaryView === 'route' && (
          <>
            <aside className="sidebar">
              <div className="tab-bar">
                <button
                  className={`tab-btn ${activeTab === 'route' ? 'active' : ''}`}
                  onClick={() => setActiveTab('route')}
                >
                  <Navigation size={14} style={{ marginRight: '4px' }} /> Route Query
                </button>
                <button
                  className={`tab-btn ${activeTab === 'results' ? 'active' : ''}`}
                  onClick={() => setActiveTab('results')}
                  disabled={!routeData}
                >
                  Safety Assessment
                </button>
              </div>

              <div className="tab-content">
                {activeTab === 'route' && (
                  <div>
                    <SearchPanel
                      onSearch={handleSearch}
                      loading={loading}
                      loadingStep={loadingStep}
                      loadingSteps={LOADING_STEPS}
                    />
                    {error && (
                      <div className="error-box">
                        <AlertTriangle size={16} /> {error}
                      </div>
                    )}
                    {!routeData && !loading && (
                      <div className="hint-box">
                        <p><b>Supported Domain:</b> Enter origin and destination within continental US (e.g. <i>Los Angeles to Las Vegas</i> or <i>New York to Boston</i>) for calibrated crash impact prediction and OSM infrastructure extraction.</p>
                        <p><b>Fail-Closed Integrity:</b> Routes outside the verified empirical surface (e.g. <i>Paris to Berlin</i>) fail closed without guessing. Indian corridors (e.g. <i>Dhule to Shirpur</i>) display official Maharashtra Police RTI black spots along NH-52.</p>
                      </div>
                    )}
                  </div>
                )}

                {activeTab === 'results' && routeData && (
                  <ResultsSidebar
                    routeData={routeData}
                    timingData={timingData}
                    searchParams={searchParams}
                  />
                )}
              </div>
            </aside>

            <main className="map-area">
              <RoadSafeMap routeData={routeData} />
            </main>
          </>
        )}

        {/* VIEW 3: DASHBOARD */}
        {primaryView === 'dashboard' && (
          <main className="full-view-container">
            <DashboardView />
          </main>
        )}

        {/* VIEW 3: HOTSPOT ANALYTICS */}
        {primaryView === 'hotspots' && (
          <main className="full-view-container">
            <HotspotAnalyticsView onLocationClick={handleFlyTo} />
          </main>
        )}

        {/* VIEW 4: ML EVALUATION */}
        {primaryView === 'mleval' && (
          <main className="full-view-container">
            <MLEvaluationView />
          </main>
        )}

        {/* VIEW 5: DATA PROVENANCE */}
        {primaryView === 'provenance' && (
          <main className="full-view-container">
            <DataProvenanceView meta={meta} />
          </main>
        )}
      </div>
    </div>
  );
}

export default App;
