"""
Executes Section S1 file moves:
Moves zero-reference legacy items to archive/legacy_v1/
Moves MoRTH CSVs to data/morth/
"""

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def move_path(src: Path, dst: Path):
    if not src.exists():
        print(f"SKIP (not found): {src.relative_to(ROOT)}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    print(f"MOVED: {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")

def main():
    archive_dir = ROOT / "archive" / "legacy_v1"
    archive_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. results subdirectories
    results_subdirs = [
        "data_strategy", "engineering", "final_release",
        "geographic", "modeling", "prioritization", "spatial", "temporal"
    ]
    for sub in results_subdirs:
        move_path(ROOT / "results" / sub, archive_dir / "results" / sub)
        
    # 2. src/
    move_path(ROOT / "src", archive_dir / "src")
    
    # 3. notebooks/
    move_path(ROOT / "notebooks", archive_dir / "notebooks")
    
    # 4. create_zip.py
    move_path(ROOT / "create_zip.py", archive_dir / "create_zip.py")
    
    # 5. backend.log, backend.txt
    move_path(ROOT / "backend.log", archive_dir / "backend.log")
    move_path(ROOT / "backend.txt", archive_dir / "backend.txt")
    
    # 6. duplicate (1)/(2) CSVs
    move_path(ROOT / "road-accidents-annual-2020-2024 (1).csv", archive_dir / "road-accidents-annual-2020-2024 (1).csv")
    move_path(ROOT / "india_rti_blackspots_nh52_v2 (2).csv", archive_dir / "india_rti_blackspots_nh52_v2 (2).csv")
    
    # 7. scripts
    move_path(ROOT / "scripts" / "ingest_to_db.py", archive_dir / "scripts" / "ingest_to_db.py")
    move_path(ROOT / "scripts" / "geographic_projection.py", archive_dir / "scripts" / "geographic_projection.py")
    move_path(ROOT / "scripts" / "test_corridors.py", archive_dir / "scripts" / "test_corridors.py")
    
    # 8. data geojsons
    move_path(ROOT / "data" / "india_black_spots.geojson", archive_dir / "data" / "india_black_spots.geojson")
    move_path(ROOT / "data" / "bael_route_path.geojson", archive_dir / "data" / "bael_route_path.geojson")
    move_path(ROOT / "data" / "nh65_route_path.geojson", archive_dir / "data" / "nh65_route_path.geojson")
    
    # 9. frontend/public route paths
    move_path(ROOT / "frontend" / "public" / "bael_route_path.geojson", archive_dir / "frontend" / "public" / "bael_route_path.geojson")
    move_path(ROOT / "frontend" / "public" / "nh65_route_path.geojson", archive_dir / "frontend" / "public" / "nh65_route_path.geojson")
    
    # 10. MoRTH CSVs -> data/morth/
    morth_dir = ROOT / "data" / "morth"
    morth_dir.mkdir(parents=True, exist_ok=True)
    
    morth_files = [
        "road-accidents-2024-cities-accidents-fatalities.csv",
        "road-accidents-2024-cities-fatalities-mode.csv",
        "road-accidents-2024-cities-fatalities-traffic-violation.csv",
        "road-accidents-2024-fatality-road-user.csv",
        "road-accidents-2024-safety-device.csv",
        "road-accidents-2024-states-fatalities.csv",
        "road-accidents-2024-states-road-accidents.csv",
        "road-accidents-2024-type-of-collision.csv",
        "road-accidents-2024-type-of-license.csv",
        "road-accidents-2024-type-of-violation.csv",
        "road-accidents-2024-victims-crime-vehicle.csv",
        "road-accidents-annual-2020-2024.csv",
        "road-accidents-in-india-2024.pdf",
        "road-accidents-registrations-density-2014-24.csv",
        "ADSI_Table_1A.2_2.csv",
        "3af0e158-4595-4118-b18a-f324662582cf.csv"
    ]
    for mf in morth_files:
        move_path(ROOT / mf, morth_dir / mf)

if __name__ == "__main__":
    main()
