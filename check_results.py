#!/usr/bin/env python3
"""Analyze JSONL output file."""
import json

def analyze_jsonl(filename):
    """Analyze JSONL file and print summary."""
    print(f"📊 Analyzing {filename}...\n")
    
    total = 0
    high_conf = 0
    
    with open(filename, 'r') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            total += 1
            
            conf = data.get('confidence', 0)
            answer = data.get('final_answer', 'None')
            
            status = "✅" if conf > 0.5 else "⚠️"
            if conf > 0.5:
                high_conf += 1
            
            print(f"{status} {data['id']}")
            print(f"   Confidence: {conf:.2f}")
            print(f"   Answer: {str(answer)[:60]}")
            print()
    
    print("="*60)
    print(f"High confidence (>0.5): {high_conf}/{total} ({high_conf/total*100:.1f}%)")

if __name__ == "__main__":
    analyze_jsonl("outputs_hybrid.jsonl")
