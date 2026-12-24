# Frontend API Consumers Audit

This document records every `/api/` endpoint invoked in `frontend/src`, the consuming component, and the response fields inspected.

| Component File | Line | API Endpoint | Response Fields Read | Source Code Snippet |
| :--- | :---: | :--- | :--- | :--- |
| `frontend/src/App.jsx` | 40 | `/api/route-risk` | `data` | `const res = await axios.post('/api/route-risk', {` |
| `frontend/src/api/schema.d.ts` | 41 | `/api/v1/provenance` | *None / Unparsed* | `"/api/v1/provenance": {` |
| `frontend/src/api/schema.d.ts` | 62 | `/api/v1/severity/predict` | *None / Unparsed* | `"/api/v1/severity/predict": {` |
| `frontend/src/api/schema.d.ts` | 83 | `/api/v1/priorities/candidates` | *None / Unparsed* | `"/api/v1/priorities/candidates": {` |
| `frontend/src/api/schema.d.ts` | 104 | `/api/v1/priorities/{section_id}` | *None / Unparsed* | `"/api/v1/priorities/{section_id}": {` |
| `frontend/src/api/schema.d.ts` | 124 | `/api/v1/spatial/chainage` | *None / Unparsed* | `"/api/v1/spatial/chainage": {` |
| `frontend/src/api/schema.d.ts` | 145 | `/api/v1/spatial/{section_id}` | *None / Unparsed* | `"/api/v1/spatial/{section_id}": {` |
| `frontend/src/components/AccountabilityPanel.jsx` | 11 | `/api/india/blackspot-trends` | `data`, `features`, `geojson`, `summary` | `axios.get('/api/india/blackspot-trends')` |
| `frontend/src/components/FactorsPanel.jsx` | 9 | `/api/factors` | `top_factors` | `axios.get('/api/factors').then(r => {` |
| `frontend/src/components/ResultsSidebar.jsx` | 10 | `/api/safe-window` | `data` | `axios.post('/api/safe-window', {` |
| `frontend/src/components/RoadSafeMap.jsx` | 257 | `/api/hotspots` | `geojson`, `map` | `axios.get('/api/hotspots').catch(() => ({ data: null })),` |
| `frontend/src/components/RoadSafeMap.jsx` | 258 | `/api/india/blackspots` | `geojson`, `map` | `axios.get('/api/india/blackspots').catch(() => ({ data: null })),` |
| `frontend/src/components/RoadSafeMap.jsx` | 261 | `/api/india/blackspot-trends` | `geojson`, `map` | `axios.get('/api/india/blackspot-trends').catch(() => ({ data: null }))` |
| `frontend/src/legacy_phase7/features/map/ChainageExplorer.tsx` | 24 | `/api/v1/spatial/chainage` | *None / Unparsed* | `const { data, error } = await apiClient.GET("/api/v1/spatial/chainage", {});` |
| `frontend/src/legacy_phase7/features/overview/Overview.tsx` | 16 | `/api/v1/spatial/chainage` | *None / Unparsed* | `apiClient.GET("/api/v1/spatial/chainage", {}),` |
| `frontend/src/legacy_phase7/features/overview/Overview.tsx` | 17 | `/api/v1/priorities/candidates` | *None / Unparsed* | `apiClient.GET("/api/v1/priorities/candidates", { params: { query: { limit: 100 } } })` |
| `frontend/src/legacy_phase7/features/priorities/PriorityExplorer.tsx` | 17 | `/api/v1/priorities/candidates` | *None / Unparsed* | `const { data, error: apiErr } = await apiClient.GET("/api/v1/priorities/candidates", {` |
| `frontend/src/legacy_phase7/features/provenance/Provenance.tsx` | 15 | `/api/v1/provenance` | *None / Unparsed* | `const { data: res } = await apiClient.GET("/api/v1/provenance");` |
| `frontend/src/legacy_phase7/features/sections/SectionDetailPanel.tsx` | 17 | `/api/v1/priorities/{section_id}` | `priority`, `section`, `spatial` | `const { data: res, error } = await apiClient.GET("/api/v1/priorities/{section_id}", {` |
| `frontend/src/legacy_phase7/features/severity/SeverityPredictor.tsx` | 47 | `/api/v1/severity/predict` | *None / Unparsed* | `const { data, error: apiErr } = await apiClient.POST("/api/v1/severity/predict", {` |
