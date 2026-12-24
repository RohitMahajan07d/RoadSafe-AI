## Technical Skills Demonstrated in RoadSafe

### Machine Learning
- Binary and multiclass classification
- Class imbalance handling (class_weight, SMOTE evaluation, sample weighting)
- Spatial cross-validation (beyond standard random split)
- SHAP explainability
- Feature engineering from raw data (binning, scaling, cyclic time)
- Model selection and comparison (RandomForest vs XGBoost)

### Data Engineering
- Large dataset handling (2.85GB, 7.7M records)
- Stratified sampling strategy (by state/severity)
- Feature engineering pipeline mapping complex strings to ML inputs
- Data leakage detection and prevention (Caught severity target leakage mid-project and rapidly re-architected the model to fix it)

### Backend Development
- FastAPI REST API design
- External API integration (OSRM routing, Nominatim geocoding)
- GeoJSON generation and serving
- Startup lifespan management to cache heavy models in memory

### Frontend Development  
- React component architecture using Vite
- Leaflet.js GIS mapping integration
- Real-time API integration with Axios
- Responsive professional dark-theme UI development

### DevOps
- Docker containerization
- Docker Compose multi-service setup
- Nginx reverse proxy configuration

### Research Skills
- Dual-dataset methodology bridging domain knowledge with scalable ML
- Statistical testing (Chi-square, ANOVA)
- Honest limitation documentation and bias acknowledgment
- Spatial analysis concepts (hotspot clustering)

## Honest Weakness to Acknowledge in Interviews
"Our model shows a spatial generalization gap — CV F1=0.44 but test F1=0.27. This tells me the model partially relies on geographic memorization rather than purely universal physical rules. In a production system, I would use more geographically diverse training data across multiple continents, and explore graph-based spatial models like Graph Neural Networks."
