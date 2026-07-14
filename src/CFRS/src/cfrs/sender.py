#!/usr/bin/env python3
import csv, socket, struct, time, zlib

CSV_FILE = "/home/vedh/CF_RS/results/formation_log_2.csv"
UDP_DEST = ("127.0.0.1", 5005)
STATE_MAP = {"SPLAY": 1, "LDAG_VIZ": 2, "RIGIDITY_VIZ": 3}

# Set to a state name to replay only that state, e.g. "RIGIDITY_VIZ" or "LDAG_VIZ".
# Set to None to replay all states in order.
FILTER_STATE = "RIGIDITY_VIZ"

def pack(state, agents):
    payload = struct.pack('<II', state, len(agents))
    for aid, x, y in agents:
        payload += struct.pack('<Iff', aid, x, y)
    return payload + struct.pack('<I', zlib.crc32(payload) & 0xFFFFFFFF)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

while True:
    with open(CSV_FILE, newline='') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        n = sum(1 for c in cols if c.startswith('x'))
        for row in reader:
            if FILTER_STATE and row['state'] != FILTER_STATE:
                continue
            agents = [(i, float(row[f'x{i}']), float(row[f'y{i}']))
                      for i in range(1, n + 1) if row.get(f'x{i}')]
            sock.sendto(pack(STATE_MAP.get(row['state'], 1), agents), UDP_DEST)
            time.sleep(0.01)
