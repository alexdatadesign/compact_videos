#!/usr/bin/env python3
import json
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze ONVIF log files and calculate motion statistics.")
    parser.add_argument("files", nargs="+", help="One or more .jsonl log files to analyze")
    return parser.parse_args()

def is_true(val):
    if val is None: return False
    return str(val).lower() in ("true", "1", "yes")

def analyze_file(filepath):
    events_per_type = defaultdict(int)
    total_events = 0
    inferred_stops = 0
    
    # Track motion spans per topic/source key
    # motion_spans[key] = [(start, end), ...]
    motion_spans = defaultdict(list)
    active_motions = {} # key -> start_time
    
    first_ts = None
    last_ts = None

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                
                total_events += 1
                topic = data.get("topic", "unknown")
                event_name = data.get("event", "event")
                events_per_type[event_name] += 1
                
                if data.get("inferred_stopped"):
                    inferred_stops += 1
                
                # Parse timestamp
                ts_str = data.get("ts")
                if not ts_str: continue
                
                try:
                    ts = datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
                except ValueError:
                    continue
                
                if first_ts is None or ts < first_ts: first_ts = ts
                if last_ts is None or ts > last_ts: last_ts = ts
                
                # Unique key for this specific motion rule
                rule = data.get("src_Rule") or data.get("src_Source") or "default"
                key = f"{topic}|{rule}"

                is_motion_true = is_true(data.get("data_IsMotion")) or is_true(data.get("data_State"))
                is_motion_topic = any(k in topic.lower() for k in ["motion", "fielddetector", "linecrossing", "intrusion"])
                
                if is_motion_topic:
                    if is_motion_true:
                        if key not in active_motions:
                            active_motions[key] = ts
                    else:
                        if key in active_motions:
                            start = active_motions.pop(key)
                            motion_spans[key].append((start, ts))

    except Exception as e:
        print(f"Error reading {filepath}: {e}", file=sys.stderr)
        return None

    # Close any ongoing motions at the end of the file
    if last_ts:
        for key, start in active_motions.items():
            motion_spans[key].append((start, last_ts))

    return {
        "filename": Path(filepath).name,
        "total_events": total_events,
        "events_per_type": dict(events_per_type),
        "inferred_stops": inferred_stops,
        "motion_spans": motion_spans,
        "first_ts": first_ts,
        "last_ts": last_ts
    }

def print_stats(stats):
    if not stats: return
    
    print("=" * 60)
    print(f" LOG ANALYSIS: {stats['filename']}")
    print("=" * 60)
    
    duration = 0
    if stats['first_ts'] and stats['last_ts']:
        duration = (stats['last_ts'] - stats['first_ts']).total_seconds()
    
    print(f"Total Events:   {stats['total_events']}")
    print(f"Time Range:     {stats['first_ts'].strftime('%H:%M:%S') if stats['first_ts'] else 'N/A'} - {stats['last_ts'].strftime('%H:%M:%S') if stats['last_ts'] else 'N/A'}")
    print(f"Total Period:   {duration:.1f}s (~{duration/60:.1f}m)")
    
    print("\nEvents by type:")
    for etype, count in sorted(stats['events_per_type'].items()):
        print(f"  - {etype:18}: {count}")
    
    print("\nMotion Statistics:")
    total_motion_sec = 0
    # Combine all motion topics into unique time blocks so we don't double-count
    # if multiple rules fire at once.
    all_intervals = []
    for topic, intervals in stats['motion_spans'].items():
        all_intervals.extend(intervals)
    
    # Merge overlapping intervals
    merged = []
    if all_intervals:
        all_intervals.sort(key=lambda x: x[0])
        curr_start, curr_end = all_intervals[0]
        for next_start, next_end in all_intervals[1:]:
            if next_start <= curr_end:
                curr_end = max(curr_end, next_end)
            else:
                merged.append((curr_start, curr_end))
                curr_start, curr_end = next_start, next_end
        merged.append((curr_start, curr_end))
    
    for start, end in merged:
        total_motion_sec += (end - start).total_seconds()
    
    percentage = (total_motion_sec / duration * 100) if duration > 0 else 0
    
    print(f"  - Total Movements:  {len(merged)}")
    print(f"  - Combined Motion:  {total_motion_sec:.1f}s")
    print(f"  - Activity Level:   {percentage:.1f}% of total period")
    print(f"  - Inferred Stops:   {stats['inferred_stops']} (AcuSense-style)")
    
    if stats['motion_spans']:
        print("\nBreakdown by Topic|Rule:")
        for key, intervals in stats['motion_spans'].items():
            t_sec = sum((e - s).total_seconds() for s, e in intervals)
            print(f"  - {key}: {len(intervals)} events, {t_sec:.1f}s total")
    
    print("\n")

def main():
    args = parse_args()
    for f in args.files:
        stats = analyze_file(f)
        print_stats(stats)

if __name__ == "__main__":
    main()
