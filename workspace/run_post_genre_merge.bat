@echo off
REM After genre shards finish: merge MusiCNN tags, then build section chunks.
cd /d %~dp0..
set COMPOSE=docker compose -f docker-compose.yml

echo [1/2] Merging genre shards...
%COMPOSE% run --rm genre-chunks python workspace/build_genre_chunks.py --merge-shards
if errorlevel 1 exit /b 1

echo [2/2] Building section chunks (energy heuristic)...
%COMPOSE% run --rm genre-chunks python workspace/build_section_chunks.py --resume
if errorlevel 1 exit /b 1

echo Done. Outputs:
echo   workspace\data\genre_chunks.jsonl
echo   workspace\data\section_chunks.jsonl
