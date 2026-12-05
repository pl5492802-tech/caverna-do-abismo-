// Gerado por tools/gerar_lobby.py: nao edite a mao.
#ifndef LOBBY_DATA_H
#define LOBBY_DATA_H

#include <stdint.h>

enum {
	LOBBY_BG_W = 1280,
	LOBBY_BG_H = 720,
	LOBBY_ATLAS_W = 512,
	LOBBY_ATLAS_H = 224,
};

// Sprites do atlas: x, y, largura, altura em texels.
typedef struct {
	uint16_t x, y, w, h;
} LobbyRect;

enum { LOBBY_SPR_CONFIG, LOBBY_SPR_JOGAR, LOBBY_SPR_SAIR, LOBBY_SPR_BARRA, LOBBY_SPR_CHAMA, LOBBY_SPR_BRILHO, LOBBY_SPR_BRASA, LOBBY_SPR_PAINEL, LOBBY_SPRITES };
static const LobbyRect lobby_rects[LOBBY_SPRITES] = {
	[LOBBY_SPR_CONFIG] = { 0, 0, 274, 59 },
	[LOBBY_SPR_JOGAR] = { 276, 0, 114, 42 },
	[LOBBY_SPR_SAIR] = { 392, 0, 79, 36 },
	[LOBBY_SPR_BARRA] = { 0, 61, 484, 64 },
	[LOBBY_SPR_CHAMA] = { 0, 127, 29, 34 },
	[LOBBY_SPR_BRILHO] = { 31, 127, 64, 64 },
	[LOBBY_SPR_BRASA] = { 97, 127, 8, 8 },
	[LOBBY_SPR_PAINEL] = { 107, 127, 8, 8 },
};

// Centros (em pixels de 1280x720) onde a arte original desenha cada item.
#define LOBBY_JOGAR_CX 971.9f
#define LOBBY_JOGAR_CY 301.0f
#define LOBBY_CONFIG_CX 971.9f
#define LOBBY_CONFIG_CY 363.7f
#define LOBBY_SAIR_CX 972.3f
#define LOBBY_SAIR_CY 424.0f
#define LOBBY_CHAMA_CX 973.6f
#define LOBBY_CHAMA_CY 261.2f
#define LOBBY_FOGUEIRA_X 736.7f
#define LOBBY_FOGUEIRA_Y 472.2f

extern const uint16_t lobby_bg[LOBBY_BG_W * LOBBY_BG_H];
extern const uint32_t lobby_atlas[LOBBY_ATLAS_W * LOBBY_ATLAS_H];

#endif
