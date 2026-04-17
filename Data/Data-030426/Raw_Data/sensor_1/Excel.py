"""
SuperEllen SPAD32 Binary Decoder
Decodes SuperEllen_zip00000001-2.txt (hex dump of .bin) into a structured
multi-sheet .xlsx with decimal + binary representations for every field.

Binary format per MATLAB ReadZipData.m:
  [uint32 frmN] [uint32 frmId×N] [uint64 frmTs×N] [uint32 frmPix×N]
  [uint8 frmRow×P] [uint8 frmCol×P] [uint8 frmTdc×P]  where P = Σ frmPix
"""

import struct, numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from datetime import datetime
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────────────
INPUT_TXT  = "SuperEllen_zip00000001-2.txt"
OUTPUT_XLS = "SuperEllen_Decoded.xlsx"
MAX_LINES  = 100_000   # hex lines to read (16 bytes each → 1.6 MB binary)

# ── 1. Parse hex dump → raw bytes ─────────────────────────────────────────────
print("Reading hex dump …")
raw = bytearray()
with open(INPUT_TXT, 'r', errors='replace') as f:
    for i, line in enumerate(f):
        if i >= MAX_LINES: break
        for tok in line.strip().split():
            raw += bytes.fromhex(tok)
print(f"  {len(raw):,} bytes from {MAX_LINES:,} lines")

# ── 2. Decode binary blocks ────────────────────────────────────────────────────
data, pos, N = bytes(raw), 0, len(raw)
event_rows, frame_rows = [], []
block_id = 0

while pos < N:
    if pos + 4 > N: break
    frmN = struct.unpack_from('<I', data, pos)[0]; pos += 4
    if frmN == 0: break
    if pos + frmN*4  > N: break
    frmId  = np.frombuffer(data, '<u4', frmN, pos); pos += frmN*4
    if pos + frmN*8  > N: break
    frmTs  = np.frombuffer(data, '<u8', frmN, pos); pos += frmN*8
    if pos + frmN*4  > N: break
    frmPix = np.frombuffer(data, '<u4', frmN, pos).astype(int); pos += frmN*4
    totPix = int(frmPix.sum())
    if pos + totPix*3 > N: break
    frmRow = np.frombuffer(data, 'u1', totPix, pos); pos += totPix
    frmCol = np.frombuffer(data, 'u1', totPix, pos); pos += totPix
    frmTdc = np.frombuffer(data, 'u1', totPix, pos); pos += totPix

    offsets = np.concatenate([[0], np.cumsum(frmPix)])
    for fi in range(frmN):
        fid, ts, pc = int(frmId[fi]), int(frmTs[fi]), int(frmPix[fi])
        s, e = int(offsets[fi]), int(offsets[fi+1])
        frame_rows.append((block_id, fi, fid, ts, pc))
        if pc == 0:
            event_rows.append((block_id, fi, fid, ts, pc, None, None, None))
        else:
            for k in range(pc):
                event_rows.append((
                    block_id, fi, fid, ts, pc,
                    int(frmRow[s+k]), int(frmCol[s+k]), int(frmTdc[s+k])
                ))
    block_id += 1

print(f"  {block_id} blocks | {len(frame_rows):,} frames | {len(event_rows):,} events")

# ── 3. Build DataFrames ────────────────────────────────────────────────────────
ev = pd.DataFrame(event_rows,
    columns=['Block_ID','Frame_Index','Frame_ID','Timestamp','Pixel_Count','Row','Col','TDC'])

fr = pd.DataFrame(frame_rows,
    columns=['Block_ID','Frame_Index','Frame_ID','Timestamp','Pixel_Count'])
fr['Frame_ID_Gap']       = fr['Frame_ID'].diff().fillna(0).astype(int)
fr['Timestamp_Gap_Ticks']= fr['Timestamp'].diff().fillna(0).astype(int)

# Binary string columns
ev['Frame_ID_Bin']  = ev['Frame_ID'].apply(lambda x: format(int(x),'032b'))
ev['Timestamp_Bin'] = ev['Timestamp'].apply(lambda x: format(int(x),'064b'))
ev['Pix_Cnt_Bin']   = ev['Pixel_Count'].apply(lambda x: format(int(x),'032b'))
ev['Row_Bin']       = ev['Row'].apply(lambda x: format(int(x),'08b') if pd.notna(x) else '')
ev['Col_Bin']       = ev['Col'].apply(lambda x: format(int(x),'08b') if pd.notna(x) else '')
ev['TDC_Bin']       = ev['TDC'].apply(lambda x: format(int(x),'08b') if pd.notna(x) else '')

fr['Frame_ID_Bin']  = fr['Frame_ID'].apply(lambda x: format(int(x),'032b'))
fr['Timestamp_Bin'] = fr['Timestamp'].apply(lambda x: format(int(x),'064b'))

# Block summary
blk = ev.groupby('Block_ID').agg(
    Frames=('Frame_Index','nunique'), Photons=('TDC','count'),
    First_Frame_ID=('Frame_ID','first'), Last_Frame_ID=('Frame_ID','last'),
    First_Timestamp=('Timestamp','first'), Last_Timestamp=('Timestamp','last'),
    Mean_TDC=('TDC','mean'), Std_TDC=('TDC','std'),
).round(2).reset_index()

# TDC distribution
tdc_valid = ev['TDC'].dropna().astype(int)
tdc_hist  = tdc_valid.value_counts().sort_index().reset_index()
tdc_hist.columns = ['TDC_Dec','Count']
tdc_hist['TDC_Bin']      = tdc_hist['TDC_Dec'].apply(lambda x: format(x,'08b'))
tdc_hist['TDC_Hex']      = tdc_hist['TDC_Dec'].apply(lambda x: format(x,'02X'))
tdc_hist['Fraction_Pct'] = (tdc_hist['Count']/len(tdc_valid)*100).round(4)

# Sync analysis
ts = fr['Timestamp'].astype(int)
sync = pd.DataFrame({'Metric':[
    'Total frames decoded','Total photon events',
    'Timestamp monotone (Sensor 2)','Min Timestamp (ticks)',
    'Max Timestamp (ticks)','Mean frame interval (ticks)',
    'Std frame interval (ticks)','Frame-ID step=1 (normal)',
    'Frame-ID step>1 (dropped/empty frames)','Max Frame-ID gap',
    'Sensor-1 file present','Cross-sensor sync method',
],'Value':[
    len(fr), int(tdc_valid.count()),
    'YES – strictly increasing' if ts.is_monotonic_increasing else 'NO',
    int(ts.min()), int(ts.max()),
    round(float(fr['Timestamp_Gap_Ticks'][1:].mean()),2),
    round(float(fr['Timestamp_Gap_Ticks'][1:].std()),2),
    int((fr['Frame_ID_Gap'][1:]==1).sum()),
    int((fr['Frame_ID_Gap'][1:]>1).sum()),
    int(fr['Frame_ID_Gap'].max()),
    'NOT present (Sensor-2 only file)',
    'Match frmTs_S1 == frmTs_S2 per MATLAB ReadZipData.m',
]})

# ── 4. Write Excel ─────────────────────────────────────────────────────────────
print("Writing Excel …")

# Style constants
HDR_F = PatternFill('solid', fgColor='1F3864')
HDR_T = Font(name='Calibri', bold=True, color='FFFFFF', size=10)
BIN_T = Font(name='Courier New', size=9, color='1F3864')
INT_T = Font(name='Calibri', size=9)
SML_T = Font(name='Calibri', italic=True, size=9, color='595959')
CTR   = Alignment(horizontal='center', vertical='center', wrap_text=True)
LEFT  = Alignment(horizontal='left',   vertical='center', indent=1, wrap_text=True)
THIN  = Border(*[Side(style='thin', color='BFBFBF')]*4)

SEC_COLORS = {
    'id':    '4472C4',   # blue  — identifiers
    'sync':  '375623',   # green — sync/timestamp
    'pix':   '833C00',   # brown — pixel count
    'row':   '243F60',   # navy  — row addr
    'col':   '7B2C2C',   # red   — col addr
    'tdc':   '7030A0',   # purple— TDC
}

wb = Workbook()
wb.remove(wb.active)

def hrow(ws, r, vals, bg='1F3864'):
    fill = PatternFill('solid', fgColor=bg)
    for c,v in enumerate(vals,1):
        cell = ws.cell(r,c,v)
        cell.font=HDR_T; cell.fill=fill; cell.alignment=CTR; cell.border=THIN

def desc_row(ws, r, vals):
    fill = PatternFill('solid', fgColor='D6E4F0')
    for c,v in enumerate(vals,1):
        cell = ws.cell(r,c,v)
        cell.font=SML_T; cell.fill=fill; cell.alignment=CTR; cell.border=THIN

def set_widths(ws, widths):
    for i,w in enumerate(widths,1):
        ws.column_dimensions[get_column_letter(i)].width = w

# ── Sheet 1: Schema ────────────────────────────────────────────────────────────
ws_s = wb.create_sheet("Schema")
ws_s.cell(2,1,"SuperEllen SPAD32 — Column Schema & Field Definitions").font = \
    Font(name='Calibri', bold=True, size=14, color='1F3864')
ws_s.cell(3,1,f"Source: {INPUT_TXT}  |  Lines decoded: {MAX_LINES:,}  |  {datetime.now():%Y-%m-%d %H:%M}").font=SML_T
hrow(ws_s, 5, ["Column Name","Data Type","Bit Width","Description"])
schema = [
    ["Block_ID",         "int (auto)",   "—",    "Sequential chunk index. Each chunk = one frmN…frmTdc segment in the binary stream."],
    ["Frame_Index",      "int (0-based)","—",    "Frame index within the current block (0 … frmN-1)."],
    ["Frame_ID",         "uint32",       "32",   "FPGA frame counter. Monotonically increments; gaps = empty frames not stored."],
    ["Frame_ID_Bin",     "uint32",       "32",   "Binary (MSB first) of Frame_ID. Format: 00000000101110011101100101110111."],
    ["Timestamp",        "uint64",       "64",   "FPGA sync counter (clock ticks). PRIMARY SYNC FIELD: Sensor-1 and Sensor-2 frames are coincident iff frmTs_S1 == frmTs_S2. Step ≈ 5526 ticks."],
    ["Timestamp_Bin",    "uint64",       "64",   "Binary (MSB first) of Timestamp. 64-bit representation."],
    ["Pixel_Count",      "uint32",       "32",   "Number of non-zero pixels (photon detections) in this frame. 0 = dark frame."],
    ["Pix_Cnt_Bin",      "uint32",       "32",   "Binary of Pixel_Count."],
    ["Row",              "uint8",        "8",    "Row address of photon event on 32×32 SPAD array (0–31). NaN = empty frame."],
    ["Row_Bin",          "uint8",        "8",    "Binary of Row (e.g. 00011101 = row 29)."],
    ["Col",              "uint8",        "8",    "Column address of photon event (0–31). NaN = empty frame."],
    ["Col_Bin",          "uint8",        "8",    "Binary of Col."],
    ["TDC",              "uint8",        "8",    "TDC code for photon event (valid: 1–253; 0/255 = invalid edge codes). ~205 ps per code. Used for coincidence: |TDC_S1 − TDC_S2| ≤ window (default 10 codes ≈ 2 ns)."],
    ["TDC_Bin",          "uint8",        "8",    "Binary of TDC code (e.g. 10010001 = 145)."],
    ["Frame_ID_Gap",     "int (delta)",  "—",    "(Frame Summary) Frame_ID difference from previous row. 1 = consecutive; >1 = empty frames skipped by FPGA."],
    ["Timestamp_Gap_Ticks","int (delta)","—",    "(Frame Summary) Timestamp step in FPGA ticks from previous frame. Uniform = stable sync clock."],
]
for ri, row_data in enumerate(schema, 6):
    ws_s.cell(ri,1,row_data[0]).font = Font(name='Calibri', bold=True, size=10)
    ws_s.cell(ri,2,row_data[1]).font = BIN_T
    ws_s.cell(ri,3,row_data[2]).font = BIN_T
    ws_s.cell(ri,4,row_data[3]).font = SML_T
    for c in range(1,5):
        ws_s.cell(ri,c).alignment = LEFT if c==4 else CTR
        ws_s.cell(ri,c).border    = THIN
    ws_s.row_dimensions[ri].height = 32
set_widths(ws_s, [22, 14, 10, 90])

# ── Sheet 2: Events ────────────────────────────────────────────────────────────
ws_ev = wb.create_sheet("Events")

# Section headers row 1
for (s,e,lbl,col) in [
    (1,2,'Block/Frame IDs',              SEC_COLORS['id']),
    (3,4,'Frame ID — uint32',            SEC_COLORS['id']),
    (5,6,'Timestamp / Sync Counter — uint64', SEC_COLORS['sync']),
    (7,8,'Pixel Count — uint32',         SEC_COLORS['pix']),
    (9,10,'Row Address — uint8',         SEC_COLORS['row']),
    (11,12,'Col Address — uint8',        SEC_COLORS['col']),
    (13,14,'TDC Code — uint8',           SEC_COLORS['tdc']),
]:
    if s < e: ws_ev.merge_cells(start_row=1,start_column=s,end_row=1,end_column=e)
    c = ws_ev.cell(1,s,lbl)
    c.font = HDR_T; c.fill = PatternFill('solid',fgColor=col); c.alignment=CTR

# Column headers row 2
hrow(ws_ev, 2, [
    "Block\nID","Frame\nIndex",
    "Frame ID\nDecimal","Frame ID\nBinary (32-bit)",
    "Timestamp\nDecimal","Timestamp\nBinary (64-bit)",
    "Pixel Count\nDecimal","Pixel Count\nBinary (32-bit)",
    "Row\nDecimal","Row\nBinary (8-bit)",
    "Col\nDecimal","Col\nBinary (8-bit)",
    "TDC Code\nDecimal","TDC Code\nBinary (8-bit)",
])
# Description row 3
desc_row(ws_ev, 3, [
    "Chunk #","Frame idx",
    "uint32","32-bit MSB-first",
    "uint64 sync counter\n(match S1↔S2)","64-bit MSB-first",
    "Photons/frame","32-bit",
    "0–31","8-bit",
    "0–31","8-bit",
    "1–253 valid\n(~205 ps/code)","8-bit",
])
ws_ev.row_dimensions[1].height=16
ws_ev.row_dimensions[2].height=36
ws_ev.row_dimensions[3].height=36

# Data rows — fast append
BIN_COLS_1IDX = {4,6,8,10,12,14}
for _, r in ev.iterrows():
    ws_ev.append([
        int(r['Block_ID']), int(r['Frame_Index']),
        int(r['Frame_ID']),   str(r['Frame_ID_Bin']),
        int(r['Timestamp']),  str(r['Timestamp_Bin']),
        int(r['Pixel_Count']),str(r['Pix_Cnt_Bin']),
        int(r['Row']) if pd.notna(r['Row']) else None, str(r['Row_Bin']) or None,
        int(r['Col']) if pd.notna(r['Col']) else None, str(r['Col_Bin']) or None,
        int(r['TDC']) if pd.notna(r['TDC']) else None, str(r['TDC_Bin']) or None,
    ])

set_widths(ws_ev, [9,10, 14,36, 20,68, 13,36, 10,12, 10,12, 10,12])
ws_ev.freeze_panes = 'A4'
ws_ev.auto_filter.ref = f"A2:N{3+len(ev)}"

# ── Sheet 3: Frame Summary ─────────────────────────────────────────────────────
ws_fr = wb.create_sheet("Frame Summary")
hrow(ws_fr, 1, ["Block_ID","Frame_Index",
    "Frame_ID_Dec","Frame_ID_Bin (32-bit)",
    "Timestamp_Dec","Timestamp_Bin (64-bit)",
    "Pixel_Count","Frame_ID_Gap","Timestamp_Gap_Ticks"])
desc_row(ws_fr, 2, [
    "Block","Frame idx in block",
    "FPGA frame counter","32-bit binary",
    "FPGA sync counter","64-bit binary",
    "Photons","Gap from prev Frame_ID","Ticks from prev Timestamp"])
for _, r in fr.iterrows():
    ws_fr.append([
        int(r['Block_ID']), int(r['Frame_Index']),
        int(r['Frame_ID']),   str(r['Frame_ID_Bin']),
        int(r['Timestamp']),  str(r['Timestamp_Bin']),
        int(r['Pixel_Count']),int(r['Frame_ID_Gap']),int(r['Timestamp_Gap_Ticks'])
    ])
set_widths(ws_fr, [9,10, 14,36, 20,68, 12,14,20])
ws_fr.freeze_panes = 'A3'

# ── Sheet 4: Block Summary ─────────────────────────────────────────────────────
ws_bk = wb.create_sheet("Block Summary")
hrow(ws_bk, 1, list(blk.columns))
for _, r in blk.iterrows():
    ws_bk.append(list(r))
set_widths(ws_bk, [10,12,12,16,16,20,20,10,10])

# ── Sheet 5: TDC Distribution ─────────────────────────────────────────────────
ws_td = wb.create_sheet("TDC Distribution")
hrow(ws_td, 1, ["TDC_Dec","TDC_Bin (8-bit)","TDC_Hex","Count","Fraction (%)"])
desc_row(ws_td, 2, ["0–255 uint8","8-bit binary","Hex code","Events observed","% of total events"])
for _, r in tdc_hist.iterrows():
    ws_td.append([int(r['TDC_Dec']), str(r['TDC_Bin']), str(r['TDC_Hex']),
                  int(r['Count']), float(r['Fraction_Pct'])])
set_widths(ws_td, [12, 16, 10, 12, 14])
ws_td.freeze_panes = 'A3'

# ── Sheet 6: Sync Analysis ─────────────────────────────────────────────────────
ws_sy = wb.create_sheet("Sync Analysis")
ws_sy.cell(1,1,"Sensor-2 Internal Sync Validation (Cross-sensor requires Sensor-1 file)").font = \
    Font(name='Calibri', bold=True, size=13, color='1F3864')
hrow(ws_sy, 3, ["Metric", "Value"])
for ri, row_data in enumerate(zip(sync['Metric'], sync['Value']), 4):
    ws_sy.cell(ri, 1, row_data[0]).font = Font(name='Calibri', bold=True, size=10)
    ws_sy.cell(ri, 2, str(row_data[1])).font = INT_T
    for c in [1,2]:
        ws_sy.cell(ri,c).alignment = LEFT; ws_sy.cell(ri,c).border = THIN
set_widths(ws_sy, [42, 50])

# ── Save ───────────────────────────────────────────────────────────────────────
wb.save(OUTPUT_XLS)
print(f"Done → {OUTPUT_XLS}")
