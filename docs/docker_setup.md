# RoadSafe Docker Setup

To run the entire RoadSafe stack using Docker:

1. Install **Docker Desktop** (or Docker Engine and Docker Compose on Linux).
2. Open a terminal in the root directory of the project.
3. Run the following command:
   ```bash
   docker-compose up --build
   ```
4. Open your browser and navigate to: http://localhost:3000

*Note: The first build will take 5-10 minutes as it downloads the Python and Node.js base images, installs all ML and frontend dependencies, and builds the React production bundle.*
