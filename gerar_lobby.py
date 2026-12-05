#!/usr/bin/env python3
"""Gera lobby_data.c / lobby_data.h a partir de assets/lobby_fonte.jpg.

Uso: python3 tools/gerar_lobby.py   (na raiz do projeto)
Precisa de: pillow, numpy, opencv-python (so para borrar/mediana).

O que sai:
  * fundo 1280x720 em R5G6B5 (sem o menu desenhado: ele vira sprites)
  * atlas A8R8G8B8 com os rotulos Jogar/Configuracao/Sair, a barra de selecao,
    a chama, o brilho da fogueira, uma brasa e um painel escuro
"""
import os, sys
import numpy as np
import cv2
from PIL import Image

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTE = os.path.join(RAIZ, "assets", "lobby_fonte.jpg")
OUT_W, OUT_H = 1280, 720

src = np.asarray(Image.open(FONTE).convert("RGB")).astype(np.float32)
SH, SW = src.shape[:2]
S = OUT_W / SW                       # escala uniforme (a arte e ultra-wide)
IMG_H = round(SH * S)                # 576
Y0 = (OUT_H - IMG_H) // 2            # faixa preta/esfumada em cima e embaixo


def rect(a, x0, y0, x1, y1):
    return a[y0:y1, x0:x1]


# ---------------------------------------------------------------- fundo limpo
# Apaga barra, chama e textos do menu interpolando o fundo (fumaca) na vertical.
clean = src.copy()
H, W = clean.shape[:2]
# (x0, x1, y0, y1) em pixels da arte original: tudo o que o menu desenha.
retangulos = [
    (866, 1462, 200, 314),   # barra + chama
    (866, 1462, 318, 376),   # Configuracao
    (866, 1462, 396, 450),   # Sair
]
rng = np.random.default_rng(7)
suave = np.stack([cv2.medianBlur(np.clip(src[..., k], 0, 255).astype(np.uint8), 9) for k in range(3)], -1).astype(np.float32)


def preencher(x0, x1, y0, y1):
    """Equacao de Laplace no retangulo, com a borda vinda da arte sem as faiscas."""
    h, w = y1 - y0, x1 - x0
    u = suave[y0 - 1:y1 + 1, x0 - 1:x1 + 1].copy()
    # chute inicial: media das bordas
    u[1:-1, 1:-1] = u[0, :, :].mean(0)
    for _ in range(9000):
        u[1:-1, 1:-1] = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
    return u[1:-1, 1:-1]


for x0, x1, y0, y1 in retangulos:
    banda = preencher(x0, x1, y0, y1)
    banda = banda + rng.normal(0, 2.0, banda.shape)
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    m[5:-5, 8:-8] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), 3)[:, :, None]
    clean[y0:y1, x0:x1] = clean[y0:y1, x0:x1] * (1 - m) + banda * m
clean = np.clip(clean, 0, 255)


def to_out(a):
    return cv2.resize(a, (OUT_W, IMG_H), interpolation=cv2.INTER_AREA)


orig_o = to_out(src)
clean_o = to_out(clean)

# ----------------------------------------------------------------- fundo 1280x720
bg = np.zeros((OUT_H, OUT_W, 3), np.float32)
bg[Y0:Y0 + IMG_H] = clean_o
topo = cv2.GaussianBlur(clean_o[:6].mean(0, keepdims=True), (0, 0), 25)[0]
base = cv2.GaussianBlur(clean_o[-6:].mean(0, keepdims=True), (0, 0), 25)[0]
for i in range(Y0):
    f = (1.0 - i / float(Y0)) ** 1.6
    bg[Y0 - 1 - i] = topo * f
    bg[Y0 + IMG_H + i] = base * f


def to565(a):
    # dithering branco leve: esconde as faixas na fumaca escura
    r = rng.uniform(-0.5, 0.5, a.shape[:2])
    r5 = np.clip(np.rint(a[..., 0] / 255 * 31 + r), 0, 31).astype(np.uint16)
    g6 = np.clip(np.rint(a[..., 1] / 255 * 63 + r), 0, 63).astype(np.uint16)
    b5 = np.clip(np.rint(a[..., 2] / 255 * 31 + r), 0, 31).astype(np.uint16)
    out = (r5 << 11) | (g6 << 5) | b5
    return out


bg565 = to565(bg)

# ------------------------------------------------------------------ sprites
def lum(a):
    return a[..., 0] * 0.3 + a[..., 1] * 0.59 + a[..., 2] * 0.11


def achar_texto(x0, x1, y0, y1):
    """Caixa do texto claro dentro de um retangulo (coordenadas da arte)."""
    sub = lum(rect(src, x0, y0, x1, y1))
    ys, xs = np.where(sub > 150)
    return x0 + xs.min(), x0 + xs.max() + 1, y0 + ys.min(), y0 + ys.max() + 1


def sprite_texto(caixa, pad=5, pad_v=14, area_min=40):
    x0, x1, y0, y1 = caixa
    x0 -= pad; x1 += pad; y0 -= pad_v; y1 += pad_v
    ox0, ox1 = int(x0 * S), int(np.ceil(x1 * S))
    oy0, oy1 = int(y0 * S), int(np.ceil(y1 * S))
    o = orig_o[oy0:oy1, ox0:ox1]
    u8 = np.clip(o, 0, 255).astype(np.uint8)
    fundo = np.stack([cv2.medianBlur(u8[..., k], 31) for k in range(3)], -1).astype(np.float32)
    l, lb = lum(o), lum(fundo)
    cor = np.percentile(o.reshape(-1, 3), 99.0, axis=0)
    lt = lum(cor[None, None, :])[0, 0]
    a = np.clip((l - lb) / max(lt - lb.mean(), 1.0), 0, 1)
    a = np.clip(a * 1.15, 0, 1) ** 0.9
    # tira faiscas soltas: so ficam as letras (blocos grandes) e o entorno delas
    n, rot, est, _ = cv2.connectedComponentsWithStats((a > 0.25).astype(np.uint8), connectivity=8)
    manter = np.zeros_like(a, np.uint8)
    for k in range(1, n):
        if est[k, cv2.CC_STAT_AREA] >= area_min:
            manter[rot == k] = 1
    manter = cv2.dilate(manter, np.ones((5, 5), np.uint8))
    a = a * manter
    rgba = np.zeros(o.shape[:2] + (4,), np.float32)
    rgba[..., :3] = cor
    rgba[..., 3] = a * 255
    cx = (x0 + x1) / 2.0 * S
    cy = (y0 + y1) / 2.0 * S + Y0
    return rgba, cx, cy


caixas = {
    "jogar": achar_texto(1085, 1240, 246, 302),
    "config": achar_texto(980, 1340, 318, 376),
    "sair": achar_texto(1090, 1230, 396, 450),
}
spr = {}
pos = {}
for nome, cx in caixas.items():
    rgba, cx_, cy_ = sprite_texto(cx, pad_v=14 if nome == "config" else 5, area_min=14 if nome == "config" else 40)
    spr[nome] = rgba
    pos[nome] = (cx_, cy_)

# barra de selecao (translucida, parda, bordas finas claras)
BW, BH = 484, 64
bx = np.linspace(0, 1, BW)[None, :]
by = np.linspace(0, 1, BH)[:, None]
borda_x = np.clip(bx / 0.09, 0, 1) * np.clip((1 - bx) / 0.16, 0, 1)
borda_x = borda_x * borda_x * (3 - 2 * borda_x)
alfa = 0.60 * borda_x * np.ones((BH, 1))
ruido = rng.normal(0, 1, (BH, BW))
ruido = cv2.GaussianBlur(ruido.astype(np.float32), (0, 0), 0.7)
barra = np.zeros((BH, BW, 4), np.float32)
barra[..., 0] = 48 + ruido * 9
barra[..., 1] = 41 + ruido * 8
barra[..., 2] = 37 + ruido * 7
barra[..., 3] = np.clip(alfa * 255 * (1 + ruido * 0.08), 0, 255)
# fios claros no topo e na base
for yy in (1, BH - 2):
    barra[yy, :, 0] = 120; barra[yy, :, 1] = 108; barra[yy, :, 2] = 96
    barra[yy, :, 3] = 150 * borda_x[0]
spr["barra"] = barra

# chama (aditiva): so o laranja, copiado da arte original
fx0, fx1, fy0, fy1 = 1146, 1180, 206, 246
f_o = orig_o[int(fy0 * S):int(np.ceil(fy1 * S)), int(fx0 * S):int(np.ceil(fx1 * S))]
f_c = clean_o[int(fy0 * S):int(np.ceil(fy1 * S)), int(fx0 * S):int(np.ceil(fx1 * S))]
d = np.clip(f_o - f_c, 0, 255)
laranja = np.clip((d[..., 0] - d[..., 2] - 70) / 60.0, 0, 1) * (d.max(-1) > 70)
laranja = cv2.GaussianBlur(laranja.astype(np.float32), (0, 0), 0.6)
chama = np.zeros(d.shape[:2] + (4,), np.float32)
chama[..., :3] = d * laranja[..., None] * 1.15
chama[..., 3] = 255
spr["chama"] = np.clip(chama, 0, 255)
fl_cx = (fx0 + fx1) / 2.0 * S
fl_cy = (fy0 + fy1) / 2.0 * S + Y0

# brilho da fogueira (aditivo) e brasa
def radial(n, cor, expo):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.sqrt((x - (n - 1) / 2) ** 2 + (y - (n - 1) / 2) ** 2) / (n / 2.0)
    a = np.clip(1 - r, 0, 1) ** expo
    out = np.zeros((n, n, 4), np.float32)
    out[..., :3] = cor
    out[..., 3] = a * 255
    return out

spr["brilho"] = radial(64, (255, 130, 45), 2.2)
spr["brasa"] = radial(8, (255, 170, 80), 1.2)
spr["painel"] = np.tile(np.array([0, 0, 0, 200], np.float32), (8, 8, 1))

# ------------------------------------------------------------------ atlas
ATLAS_W = 512
ordem = ["config", "jogar", "sair", "barra", "chama", "brilho", "brasa", "painel"]
PAD = 2
x = y = linha_h = 0
colocados = {}
for nome in ordem:
    h, w = spr[nome].shape[:2]
    if x + w + PAD > ATLAS_W:
        x, y, linha_h = 0, y + linha_h + PAD, 0
    colocados[nome] = (x, y, w, h)
    x += w + PAD
    linha_h = max(linha_h, h)
ATLAS_H = ((y + linha_h + PAD + 31) // 32) * 32
atlas = np.zeros((ATLAS_H, ATLAS_W, 4), np.float32)
for nome, (ax, ay, w, h) in colocados.items():
    s = spr[nome]
    atlas[ay:ay + h, ax:ax + w] = s
    # repete a borda 1px: evita franja no filtro bilinear
    atlas[ay - 1 if ay > 0 else ay, ax:ax + w] = s[0] if ay > 0 else atlas[ay, ax:ax + w]
    atlas[ay + h, ax:ax + w] = s[-1]
    atlas[ay:ay + h, ax - 1 if ax > 0 else ax] = s[:, 0] if ax > 0 else atlas[ay:ay + h, ax]
    atlas[ay:ay + h, ax + w] = s[:, -1]

a8 = np.clip(np.rint(atlas), 0, 255).astype(np.uint32)
atlas_words = (a8[..., 3] << 24) | (a8[..., 0] << 16) | (a8[..., 1] << 8) | a8[..., 2]

# ------------------------------------------------------------------ saida
def escrever_c(caminho_c, caminho_h):
    with open(caminho_h, "w") as h:
        h.write("// Gerado por tools/gerar_lobby.py: nao edite a mao.\n#ifndef LOBBY_DATA_H\n#define LOBBY_DATA_H\n\n#include <stdint.h>\n\n")
        h.write("enum {\n")
        h.write(f"\tLOBBY_BG_W = {OUT_W},\n\tLOBBY_BG_H = {OUT_H},\n\tLOBBY_ATLAS_W = {ATLAS_W},\n\tLOBBY_ATLAS_H = {ATLAS_H},\n}};\n\n")
        h.write("// Sprites do atlas: x, y, largura, altura em texels.\ntypedef struct {\n\tuint16_t x, y, w, h;\n} LobbyRect;\n\n")
        h.write("enum { " + ", ".join(f"LOBBY_SPR_{n.upper()}" for n in ordem) + ", LOBBY_SPRITES };\n")
        h.write("static const LobbyRect lobby_rects[LOBBY_SPRITES] = {\n")
        for n in ordem:
            ax, ay, w, hh = colocados[n]
            h.write(f"\t[LOBBY_SPR_{n.upper()}] = {{ {ax}, {ay}, {w}, {hh} }},\n")
        h.write("};\n\n")
        h.write("// Centros (em pixels de 1280x720) onde a arte original desenha cada item.\n")
        for n in ("jogar", "config", "sair"):
            h.write(f"#define LOBBY_{n.upper()}_CX {pos[n][0]:.1f}f\n#define LOBBY_{n.upper()}_CY {pos[n][1]:.1f}f\n")
        h.write(f"#define LOBBY_CHAMA_CX {fl_cx:.1f}f\n#define LOBBY_CHAMA_CY {fl_cy:.1f}f\n")
        h.write("#define LOBBY_FOGUEIRA_X %.1ff\n#define LOBBY_FOGUEIRA_Y %.1ff\n\n" % (880 * S, 478 * S + Y0))
        h.write("extern const uint16_t lobby_bg[LOBBY_BG_W * LOBBY_BG_H];\n")
        h.write("extern const uint32_t lobby_atlas[LOBBY_ATLAS_W * LOBBY_ATLAS_H];\n\n#endif\n")
    with open(caminho_c, "w") as c:
        c.write('// Gerado por tools/gerar_lobby.py: nao edite a mao.\n#include "lobby_data.h"\n\n')
        c.write("const uint16_t lobby_bg[LOBBY_BG_W * LOBBY_BG_H] = {\n")
        flat = bg565.reshape(-1)
        for i in range(0, flat.size, 24):
            c.write(",".join("0x%04x" % v for v in flat[i:i + 24]) + ",\n")
        c.write("};\n\n")
        c.write("const uint32_t lobby_atlas[LOBBY_ATLAS_W * LOBBY_ATLAS_H] = {\n")
        flat = atlas_words.reshape(-1)
        for i in range(0, flat.size, 12):
            c.write(",".join("0x%08x" % v for v in flat[i:i + 12]) + ",\n")
        c.write("};\n")


escrever_c(os.path.join(RAIZ, "lobby_data.c"), os.path.join(RAIZ, "lobby_data.h"))

# pre-visualizacoes para conferir a olho (nao entram no jogo)
prev = os.path.join(RAIZ, "tools", "previa")
os.makedirs(prev, exist_ok=True)
Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).save(os.path.join(prev, "fundo_sem_menu.png"))
Image.fromarray(np.clip(atlas, 0, 255).astype(np.uint8), "RGBA").save(os.path.join(prev, "atlas.png"))
print("ok", ATLAS_W, ATLAS_H, colocados, pos, (fl_cx, fl_cy))
