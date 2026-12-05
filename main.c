// Caverna do Abismo 3D (port para Xbox 360 com xsdk): caverna de gelo, andar, pular, atacar e vencer os inimigos.
// Abre no lobby (Jogar / Configuracao / Sair). Camera em terceira pessoa; personagem 3D com animacao de caminhada e golpe. No jogo: analogico esquerdo anda, direito controla camera, A pula, X ou RT ataca,
// Start reinicia, Back volta ao lobby.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "cave_shaders.h"
#include "lobby_data.h"
#include "xsdk/gpu.h"
#include "xsdk/kernel.h"
#include "xsdk/log.h"
#include "xsdk/present.h"
#include "xsdk/shader.h"
#include "xsdk/splash.h"
#include "xsdk/text.h"
#include "xsdk/texture.h"

enum {
	SPLASH_MS = 2000,
	BUFFERS = 2,
	SWAP_INTERVAL = 1,
	BEGIN_TIMEOUT_MS = 5000,
	CLEAR_ARGB = 0xFF0B1220,
	VERTEX_FLOATS = 8,
	STRIDE_BYTES = VERTEX_FLOATS * 4,
	COLOR_OFFSET_BYTES = 12,
	UV_OFFSET_BYTES = 24,
	TEXTURE_SIZE = 64,
	SETS = 3,
	STATIC_BOXES = 140,
	STATIC_VERTS = STATIC_BOXES * 24,
	STATIC_INDS = STATIC_BOXES * 36,
	DYN_VERTS = 1024,
	DYN_INDS = 1536,
	HUD_VERTS = 64,
	HUD_INDS = 96,
	PILLARS = 28,
	CRYSTALS = 24,
	STALACTITES = 40,
	ENEMIES = 8,
	MENU_VERTS = 256,
	MENU_INDS = 384,
	EMBERS = 40,
	LOBBY_ITEMS = 3,
	SETTINGS_ITEMS = 3,
	SENS_MIN = 1,
	SENS_MAX = 5,
};

static const int32_t STICK_DEAD_ZONE = 8000;
static const float DT = 1.0f / 60.0f;
static const float ARENA = 40.0f;
static const float CAVE_HEIGHT = 12.0f;
static const float FIELD_OF_VIEW = 1.2f;
static const float NEAR = 0.1f;
static const float FAR = 120.0f;
static const float PLAYER_RADIUS = 0.45f;

static const XsdkVertexElement layout[] = {
	{ .usage = XSDK_USAGE_POSITION, .format = XSDK_VERTEX_FLOAT3, .offset_bytes = 0 },
	{ .usage = XSDK_USAGE_COLOR, .format = XSDK_VERTEX_FLOAT3, .offset_bytes = COLOR_OFFSET_BYTES },
	{ .usage = XSDK_USAGE_TEXCOORD, .format = XSDK_VERTEX_FLOAT2, .offset_bytes = UV_OFFSET_BYTES },
};

static const float faces[6][3][3] = {
	{ { 1, 0, 0 }, { 0, 0, -1 }, { 0, 1, 0 } },
	{ { -1, 0, 0 }, { 0, 0, 1 }, { 0, 1, 0 } },
	{ { 0, 1, 0 }, { 1, 0, 0 }, { 0, 0, -1 } },
	{ { 0, -1, 0 }, { 1, 0, 0 }, { 0, 0, 1 } },
	{ { 0, 0, 1 }, { 1, 0, 0 }, { 0, 1, 0 } },
	{ { 0, 0, -1 }, { -1, 0, 0 }, { 0, 1, 0 } },
};
static const float face_shade[6] = { 0.8f, 0.7f, 1.0f, 0.45f, 0.75f, 0.65f };

typedef struct {
	float m[16];
} Matrix;

typedef struct {
	float (*v)[VERTEX_FLOATS];
	uint16_t *i;
	uint32_t nv;
	uint32_t ni;
	uint32_t max_v;
	uint32_t max_i;
} Builder;

typedef struct {
	volatile uint32_t *v;
	volatile uint32_t *i;
	uint32_t v_bytes;
	uint32_t i_count;
} Mesh;

typedef struct {
	float x0, x1, z0, z1;
} Pillar;

typedef struct {
	float x, z, hp, flash, cooldown;
	bool alive;
} Enemy;

typedef struct {
	float x, y, z, vy, yaw, pitch, hp, attack, cooldown, move_time, move_amount;
	bool won;
} Player;

typedef struct {
	XsdkShader vertex;
	XsdkShader pixel;
	XsdkTexture texture;
	XsdkSamplerState sampler;
	XsdkDepthStencilState depth;
	Mesh world;
	Mesh dyn[SETS];
	Mesh hud[SETS];
	// Lobby: fundo 1280x720, atlas dos rotulos e brilhos, e o que cada passada desenha.
	XsdkTexture lobby_bg;
	XsdkTexture lobby_atlas;
	XsdkSamplerState clamp;
	XsdkBlendState blend_off;
	XsdkBlendState blend_alpha;
	XsdkBlendState blend_add;
	Mesh menu_bg[SETS];
	Mesh menu_alpha[SETS];
	Mesh menu_add[SETS];
} Gfx;

typedef enum {
	SCREEN_LOBBY,
	SCREEN_SETTINGS,
	SCREEN_GAME,
} Screen;

typedef enum {
	ACTION_NONE,
	ACTION_PLAY,
	ACTION_QUIT,
} Action;

typedef struct {
	float x, y, vx, vy, life, max_life, size;
} Ember;

typedef struct {
	Screen screen;
	int32_t selected;
	int32_t setting;
	float fade;
	float time;
	float bar_y;
	Action action;
} Menu;

static float world_v[STATIC_VERTS][VERTEX_FLOATS];
static uint16_t world_i[STATIC_INDS + 2];
static float dyn_v[DYN_VERTS][VERTEX_FLOATS];
static uint16_t dyn_i[DYN_INDS + 2];
static float hud_v[HUD_VERTS][VERTEX_FLOATS];
static uint16_t hud_i[HUD_INDS + 2];

static Builder world_b = { world_v, world_i, 0, 0, STATIC_VERTS, STATIC_INDS };
static Builder dyn_b = { dyn_v, dyn_i, 0, 0, DYN_VERTS, DYN_INDS };
static Builder hud_b = { hud_v, hud_i, 0, 0, HUD_VERTS, HUD_INDS };
static Pillar pillars[PILLARS];
static Enemy enemies[ENEMIES];
static Player player;
static uint32_t rng_state = 12345;
static bool text_ok;
static Gfx gfx;
static Menu menu = { .screen = SCREEN_LOBBY, .bar_y = LOBBY_JOGAR_CY - 3.0f };
static Ember embers[EMBERS];
static float menu_v[3][MENU_VERTS][VERTEX_FLOATS];
static uint16_t menu_i[3][MENU_INDS + 2];
static Builder menu_b[3] = {
	{ menu_v[0], menu_i[0], 0, 0, MENU_VERTS, MENU_INDS },
	{ menu_v[1], menu_i[1], 0, 0, MENU_VERTS, MENU_INDS },
	{ menu_v[2], menu_i[2], 0, 0, MENU_VERTS, MENU_INDS },
};
static int32_t look_sensitivity = 3;
static bool look_inverted;

static float rnd(void)
{
	rng_state = rng_state * 1664525u + 1013904223u;
	return (float)((rng_state >> 8) & 0xFFFF) / 65535.0f;
}

static void write_gpu(volatile uint32_t *memory, const void *data, uint32_t size_bytes)
{
	for (uint32_t i = 0; i < size_bytes / 4; i++) {
		uint32_t word;
		memcpy(&word, (const uint8_t *)data + i * 4, 4);
		memory[i] = word;
	}
	xsdk_gpu_invalidate(xsdk_gpu_address(memory), size_bytes);
}

static void builder_reset(Builder *b)
{
	b->nv = 0;
	b->ni = 0;
}

static void add_quad(Builder *b, const float p[4][3], const float c[3], float shade)
{
	if (b->nv + 4 > b->max_v || b->ni + 6 > b->max_i)
		return;
	for (uint32_t k = 0; k < 4; k++) {
		float *const v = b->v[b->nv + k];
		v[0] = p[k][0];
		v[1] = p[k][1];
		v[2] = p[k][2];
		v[3] = c[0] * shade;
		v[4] = c[1] * shade;
		v[5] = c[2] * shade;
		v[6] = k & 1 ? 1.0f : 0.0f;
		v[7] = k & 2 ? 0.0f : 1.0f;
	}
	const uint16_t base = (uint16_t)b->nv;
	const uint16_t quad[6] = { base, base + 1, base + 2, base + 2, base + 1, base + 3 };
	memcpy(&b->i[b->ni], quad, sizeof quad);
	b->nv += 4;
	b->ni += 6;
}

static void add_quad_uv(Builder *b, const float p[4][3], const float uv[4][2], const float c[3])
{
	if (b->nv + 4 > b->max_v || b->ni + 6 > b->max_i)
		return;
	for (uint32_t k = 0; k < 4; k++) {
		float *const v = b->v[b->nv + k];
		v[0] = p[k][0];
		v[1] = p[k][1];
		v[2] = p[k][2];
		v[3] = c[0];
		v[4] = c[1];
		v[5] = c[2];
		v[6] = uv[k][0];
		v[7] = uv[k][1];
	}
	const uint16_t base = (uint16_t)b->nv;
	const uint16_t quad[6] = { base, base + 1, base + 2, base + 2, base + 1, base + 3 };
	memcpy(&b->i[b->ni], quad, sizeof quad);
	b->nv += 4;
	b->ni += 6;
}

static void add_box(Builder *b, float cx, float cy, float cz, float hx, float hy, float hz, const float col[3])
{
	const float centre[3] = { cx, cy, cz };
	const float half[3] = { hx, hy, hz };
	for (uint32_t f = 0; f < 6; f++) {
		float p[4][3];
		for (uint32_t c = 0; c < 4; c++) {
			const float across = c & 1 ? 1.0f : -1.0f;
			const float up = c & 2 ? 1.0f : -1.0f;
			for (uint32_t axis = 0; axis < 3; axis++)
				p[c][axis] = centre[axis]
					+ half[axis] * (faces[f][0][axis] + across * faces[f][1][axis] + up * faces[f][2][axis]);
		}
		add_quad(b, p, col, face_shade[f]);
	}
}

static void add_box_yaw(Builder *b, float cx, float cy, float cz, float hx, float hy, float hz, float yaw, const float col[3])
{
	const float centre[3] = { cx, cy, cz };
	const float half[3] = { hx, hy, hz };
	const float sn = sinf(yaw), cs = cosf(yaw);
	for (uint32_t f = 0; f < 6; f++) {
		float points[4][3];
		for (uint32_t c = 0; c < 4; c++) {
			const float across = c & 1 ? 1.0f : -1.0f;
			const float up = c & 2 ? 1.0f : -1.0f;
			float local_x = half[0] * (faces[f][0][0] + across * faces[f][1][0] + up * faces[f][2][0]);
			float local_z = half[2] * (faces[f][0][2] + across * faces[f][1][2] + up * faces[f][2][2]);
			points[c][0] = centre[0] + local_x * cs + local_z * sn;
			points[c][1] = centre[1] + half[1] * (faces[f][0][1] + across * faces[f][1][1] + up * faces[f][2][1]);
			points[c][2] = centre[2] - local_x * sn + local_z * cs;
		}
		add_quad(b, points, col, face_shade[f]);
	}
}

static void add_rect(Builder *b, float x0, float y0, float x1, float y1, const float col[3])
{
	const float p[4][3] = { { x0, y1, 0.01f }, { x1, y1, 0.01f }, { x0, y0, 0.01f }, { x1, y0, 0.01f } };
	add_quad(b, p, col, 1.0f);
}

static Matrix multiply(const Matrix *a, const Matrix *b)
{
	Matrix product;
	for (uint32_t column = 0; column < 4; column++) {
		for (uint32_t row = 0; row < 4; row++) {
			float sum = 0.0f;
			for (uint32_t k = 0; k < 4; k++)
				sum += a->m[k * 4 + row] * b->m[column * 4 + k];
			product.m[column * 4 + row] = sum;
		}
	}
	return product;
}

// View = pitch * yaw * translation, then perspective. Looking along -z at yaw 0.
static Matrix camera_matrix(const Player *p, float aspect)
{
	const float f = 1.0f / tanf(FIELD_OF_VIEW / 2.0f);
	const float fx = f / aspect;
	const float fz = FAR / (NEAR - FAR);
	const Matrix perspective = { { fx, 0, 0, 0, 0, f, 0, 0, 0, 0, fz, -1, 0, 0, NEAR * fz, 0 } };
	// Camera em terceira pessoa: acompanha o personagem por tras e um pouco acima.
	const float camera_x = p->x + sinf(p->yaw) * 6.2f;
	const float camera_y = p->y + 3.1f;
	const float camera_z = p->z + cosf(p->yaw) * 6.2f;
	const Matrix move = { { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -camera_x, -camera_y, -camera_z, 1 } };
	const float camera_pitch = -0.24f + p->pitch;
	const float cp = cosf(-camera_pitch);
	const float sp = sinf(-camera_pitch);
	const Matrix turn_x = { { 1, 0, 0, 0, 0, cp, sp, 0, 0, -sp, cp, 0, 0, 0, 0, 1 } };
	const float cy = cosf(-p->yaw);
	const float sy = sinf(-p->yaw);
	const Matrix turn_y = { { cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1 } };
	const Matrix turned = multiply(&turn_x, &turn_y);
	const Matrix placed = multiply(&turned, &move);
	return multiply(&perspective, &placed);
}

static float stick(int16_t value)
{
	return value > STICK_DEAD_ZONE || value < -STICK_DEAD_ZONE ? value / 32768.0f : 0.0f;
}

static void push_out(float *x, float *z, float radius)
{
	for (uint32_t i = 0; i < PILLARS; i++) {
		const Pillar *const q = &pillars[i];
		if (*x > q->x0 - radius && *x < q->x1 + radius && *z > q->z0 - radius && *z < q->z1 + radius) {
			const float left = *x - (q->x0 - radius);
			const float right = (q->x1 + radius) - *x;
			const float back = *z - (q->z0 - radius);
			const float front = (q->z1 + radius) - *z;
			float m = left;
			if (right < m)
				m = right;
			if (back < m)
				m = back;
			if (front < m)
				m = front;
			if (m == left)
				*x = q->x0 - radius;
			else if (m == right)
				*x = q->x1 + radius;
			else if (m == back)
				*z = q->z0 - radius;
			else
				*z = q->z1 + radius;
		}
	}
	const float limit = ARENA - 0.5f - radius;
	if (*x > limit)
		*x = limit;
	if (*x < -limit)
		*x = -limit;
	if (*z > limit)
		*z = limit;
	if (*z < -limit)
		*z = -limit;
}

static void build_world(void)
{
	static const float floor_c[3] = { 0.55f, 0.7f, 0.8f };
	static const float wall_c[3] = { 0.35f, 0.5f, 0.65f };
	static const float roof_c[3] = { 0.2f, 0.28f, 0.4f };
	static const float pillar_c[3] = { 0.5f, 0.7f, 0.9f };
	static const float crystal_c[3] = { 0.4f, 0.9f, 1.0f };
	static const float ice_c[3] = { 0.6f, 0.8f, 0.95f };
	builder_reset(&world_b);
	rng_state = 12345;
	const float half = ARENA + 1.0f;
	add_box(&world_b, 0, -0.5f, 0, half, 0.5f, half, floor_c);
	add_box(&world_b, 0, CAVE_HEIGHT + 0.5f, 0, half, 0.5f, half, roof_c);
	add_box(&world_b, ARENA + 0.5f, CAVE_HEIGHT / 2, 0, 0.5f, CAVE_HEIGHT / 2 + 1.0f, half, wall_c);
	add_box(&world_b, -ARENA - 0.5f, CAVE_HEIGHT / 2, 0, 0.5f, CAVE_HEIGHT / 2 + 1.0f, half, wall_c);
	add_box(&world_b, 0, CAVE_HEIGHT / 2, ARENA + 0.5f, half, CAVE_HEIGHT / 2 + 1.0f, 0.5f, wall_c);
	add_box(&world_b, 0, CAVE_HEIGHT / 2, -ARENA - 0.5f, half, CAVE_HEIGHT / 2 + 1.0f, 0.5f, wall_c);
	for (uint32_t i = 0; i < PILLARS; i++) {
		float x;
		float z;
		do {
			x = (rnd() * 2.0f - 1.0f) * (ARENA - 4.0f);
			z = (rnd() * 2.0f - 1.0f) * (ARENA - 4.0f);
		} while (fabsf(x) < 7.0f && fabsf(z) < 7.0f);
		const float r = 0.8f + rnd() * 1.4f;
		pillars[i] = (Pillar){ x - r, x + r, z - r, z + r };
		add_box(&world_b, x, CAVE_HEIGHT / 2, z, r, CAVE_HEIGHT / 2, r, pillar_c);
	}
	for (uint32_t i = 0; i < STALACTITES; i++) {
		const float x = (rnd() * 2.0f - 1.0f) * (ARENA - 2.0f);
		const float z = (rnd() * 2.0f - 1.0f) * (ARENA - 2.0f);
		const float len = 1.5f + rnd() * 3.5f;
		add_box(&world_b, x, CAVE_HEIGHT - len / 2, z, 0.3f, len / 2, 0.3f, ice_c);
	}
	for (uint32_t i = 0; i < CRYSTALS; i++) {
		const float x = (rnd() * 2.0f - 1.0f) * (ARENA - 2.0f);
		const float z = (rnd() * 2.0f - 1.0f) * (ARENA - 2.0f);
		const float h = 0.5f + rnd() * 0.9f;
		add_box(&world_b, x, h, z, 0.25f, h, 0.25f, crystal_c);
	}
}

static void reset_game(void)
{
	player = (Player){ .x = 0, .y = 0, .z = 0, .vy = 0, .yaw = 0, .pitch = 0, .hp = 100.0f };
	for (uint32_t i = 0; i < ENEMIES; i++) {
		float x;
		float z;
		do {
			x = (rnd() * 2.0f - 1.0f) * (ARENA - 3.0f);
			z = (rnd() * 2.0f - 1.0f) * (ARENA - 3.0f);
			push_out(&x, &z, 0.6f);
		} while (fabsf(x) < 12.0f && fabsf(z) < 12.0f);
		enemies[i] = (Enemy){ .x = x, .z = z, .hp = 3.0f, .alive = true };
	}
}

static uint32_t enemies_left(void)
{
	uint32_t n = 0;
	for (uint32_t i = 0; i < ENEMIES; i++)
		n += enemies[i].alive;
	return n;
}

static void update(const INPUT_STATE *input, uint16_t pressed)
{
	if (pressed & INPUT_GAMEPAD_START) {
		reset_game();
		return;
	}
	if (player.hp <= 0.0f || player.won)
		return;
	const float lx = stick(input->gamepad.thumb_lx);
	const float ly = stick(input->gamepad.thumb_ly);
	const float look_scale = (float)look_sensitivity / 3.0f;
	player.yaw -= stick(input->gamepad.thumb_rx) * 2.6f * DT * look_scale;
	player.pitch += stick(input->gamepad.thumb_ry) * 1.8f * DT * look_scale * (look_inverted ? -1.0f : 1.0f);
	if (player.pitch > 1.2f)
		player.pitch = 1.2f;
	if (player.pitch < -1.2f)
		player.pitch = -1.2f;
	const float sy = sinf(player.yaw);
	const float cy = cosf(player.yaw);
	const float fwd_x = -sy;
	const float fwd_z = -cy;
	const float speed = input->gamepad.buttons & INPUT_GAMEPAD_LEFT_THUMB ? 9.0f : 6.0f;
	const float move_x = fwd_x * ly + cy * lx;
	const float move_z = fwd_z * ly - sy * lx;
	player.x += move_x * speed * DT;
	player.z += move_z * speed * DT;
	player.move_amount = fminf(1.0f, sqrtf(move_x * move_x + move_z * move_z));
	if (player.move_amount > 0.05f)
		player.move_time += DT * (speed > 7.0f ? 13.0f : 9.0f);
	push_out(&player.x, &player.z, PLAYER_RADIUS);
	if (pressed & INPUT_GAMEPAD_A && player.y <= 0.0f)
		player.vy = 7.5f;
	player.vy -= 22.0f * DT;
	player.y += player.vy * DT;
	if (player.y < 0.0f) {
		player.y = 0.0f;
		player.vy = 0.0f;
	}
	if (player.cooldown > 0.0f)
		player.cooldown -= DT;
	if (player.attack > 0.0f)
		player.attack -= DT;
	const bool wants_attack = (pressed & INPUT_GAMEPAD_X) || input->gamepad.right_trigger > 128;
	if (wants_attack && player.cooldown <= 0.0f) {
		player.cooldown = 0.45f;
		player.attack = 0.15f;
		for (uint32_t i = 0; i < ENEMIES; i++) {
			Enemy *const e = &enemies[i];
			if (!e->alive)
				continue;
			const float dx = e->x - player.x;
			const float dz = e->z - player.z;
			const float d = sqrtf(dx * dx + dz * dz);
			if (d < 3.0f && d > 0.001f && (dx * fwd_x + dz * fwd_z) / d > 0.4f) {
				e->hp -= 1.0f;
				e->flash = 0.15f;
				e->x += dx / d * 1.2f;
				e->z += dz / d * 1.2f;
				push_out(&e->x, &e->z, 0.6f);
				if (e->hp <= 0.0f)
					e->alive = false;
			}
		}
		if (enemies_left() == 0) {
			player.won = true;
			xsdk_log_write("caverna: todos os inimigos derrotados");
		}
	}
	for (uint32_t i = 0; i < ENEMIES; i++) {
		Enemy *const e = &enemies[i];
		if (!e->alive)
			continue;
		if (e->flash > 0.0f)
			e->flash -= DT;
		if (e->cooldown > 0.0f)
			e->cooldown -= DT;
		const float dx = player.x - e->x;
		const float dz = player.z - e->z;
		const float d = sqrtf(dx * dx + dz * dz);
		if (d < 18.0f && d > 1.1f) {
			e->x += dx / d * 2.6f * DT;
			e->z += dz / d * 2.6f * DT;
			push_out(&e->x, &e->z, 0.6f);
		}
		if (d <= 1.4f && player.y < 1.0f && e->cooldown <= 0.0f) {
			player.hp -= 10.0f;
			e->cooldown = 1.0f;
			if (player.hp <= 0.0f)
				xsdk_log_write("caverna: o jogador morreu");
		}
	}
}

static void build_dynamic(void)
{
	static const float body_c[3] = { 0.7f, 0.15f, 0.15f };
	static const float head_c[3] = { 0.85f, 0.35f, 0.25f };
	static const float flash_c[3] = { 1.0f, 1.0f, 1.0f };
	static const float slash_c[3] = { 0.9f, 0.9f, 1.0f };
	static const float cloth_c[3] = { 0.30f, 0.22f, 0.16f };
	static const float leather_c[3] = { 0.18f, 0.13f, 0.10f };
	static const float skin_c[3] = { 0.72f, 0.48f, 0.34f };
	static const float hair_c[3] = { 0.24f, 0.15f, 0.09f };
	static const float steel_c[3] = { 0.68f, 0.72f, 0.78f };
	builder_reset(&dyn_b);
	for (uint32_t i = 0; i < ENEMIES; i++) {
		const Enemy *const e = &enemies[i];
		if (!e->alive)
			continue;
		add_box(&dyn_b, e->x, 0.8f, e->z, 0.45f, 0.8f, 0.45f, e->flash > 0.0f ? flash_c : body_c);
		add_box(&dyn_b, e->x, 1.95f, e->z, 0.3f, 0.3f, 0.3f, e->flash > 0.0f ? flash_c : head_c);
	}
	// Personagem jogavel 3D baseado na referencia: cabelo castanho, tronco e membros expostos, shorts de tecido gasto e espada.
	const float a = player.yaw;
	const float walk = sinf(player.move_time) * player.move_amount;
	const float leg_l = walk * 0.24f;
	const float leg_r = -walk * 0.24f;
	const float arm_swing = -walk * 0.18f;
	const float attack_pose = player.attack > 0.0f ? 1.0f : 0.0f;
	add_box_yaw(&dyn_b, player.x, player.y + 1.05f, player.z, 0.38f, 0.52f, 0.23f, a, skin_c);
	add_box_yaw(&dyn_b, player.x, player.y + 1.72f, player.z, 0.25f, 0.27f, 0.24f, a, skin_c);
	add_box_yaw(&dyn_b, player.x, player.y + 1.91f, player.z + 0.02f, 0.28f, 0.13f, 0.27f, a, hair_c);
	add_box_yaw(&dyn_b, player.x, player.y + 0.55f, player.z, 0.39f, 0.22f, 0.25f, a, cloth_c);
	add_box_yaw(&dyn_b, player.x, player.y + 0.72f, player.z, 0.40f, 0.055f, 0.26f, a, leather_c);
	add_box_yaw(&dyn_b, player.x - cosf(a) * 0.49f, player.y + 1.13f + arm_swing, player.z + sinf(a) * 0.49f, 0.14f, 0.40f, 0.15f, a, skin_c);
	add_box_yaw(&dyn_b, player.x + cosf(a) * 0.49f, player.y + 1.13f - arm_swing - attack_pose * 0.22f, player.z - sinf(a) * 0.49f - attack_pose * 0.28f, 0.14f, 0.40f, 0.15f, a, skin_c);
	add_box_yaw(&dyn_b, player.x - 0.17f * cosf(a) + sinf(a) * leg_l, player.y + 0.43f, player.z + 0.17f * sinf(a) + cosf(a) * leg_l, 0.16f, 0.43f, 0.18f, a, skin_c);
	add_box_yaw(&dyn_b, player.x + 0.17f * cosf(a) + sinf(a) * leg_r, player.y + 0.43f, player.z - 0.17f * sinf(a) + cosf(a) * leg_r, 0.16f, 0.43f, 0.18f, a, skin_c);
	add_box_yaw(&dyn_b, player.x + cosf(a) * 0.53f, player.y + 0.82f, player.z - sinf(a) * 0.53f - cosf(a) * attack_pose * 0.72f, 0.045f, 0.045f, 0.58f, a, steel_c);
	if (player.attack > 0.0f)
		add_box_yaw(&dyn_b, player.x - sinf(a) * 1.15f, player.y + 1.25f, player.z - cosf(a) * 1.15f, 0.72f, 0.07f, 0.16f, a + 0.35f, slash_c);
}

static void build_hud(void)
{
	static const float back_c[3] = { 0.1f, 0.1f, 0.1f };
	static const float hp_c[3] = { 0.8f, 0.1f, 0.1f };
	builder_reset(&hud_b);
	add_rect(&hud_b, -0.92f, 0.82f, -0.38f, 0.90f, back_c);
	float f = player.hp / 100.0f;
	if (f < 0.0f)
		f = 0.0f;
	add_rect(&hud_b, -0.91f, 0.83f, -0.91f + 0.52f * f, 0.89f, hp_c);
}

static void upload(Mesh *m, const Builder *b)
{
	m->v_bytes = b->nv * STRIDE_BYTES;
	m->i_count = b->ni;
	if (b->nv == 0)
		return;
	write_gpu(m->v, b->v, m->v_bytes);
	write_gpu(m->i, b->i, ((b->ni * 2 + 3) / 4) * 4);
}

static void draw_mesh(const Mesh *m)
{
	if (m->i_count == 0)
		return;
	xsdk_gpu_set_vertices(0, xsdk_gpu_address(m->v), m->v_bytes);
	xsdk_gpu_draw_indexed(XSDK_PRIMITIVE_TRIANGLE_LIST, xsdk_gpu_address(m->i), m->i_count, false);
}

static char *put_int(char *p, int value)
{
	char tmp[12];
	int n = 0;
	if (value < 0)
		value = 0;
	do {
		tmp[n++] = (char)('0' + value % 10);
		value /= 10;
	} while (value > 0 && n < 11);
	while (n > 0)
		*p++ = tmp[--n];
	return p;
}

static void put_str(char **p, const char *s)
{
	while (*s)
		*(*p)++ = *s++;
}

static void draw_text(void)
{
	if (!text_ok)
		return;
	char line[64];
	char *p = line;
	put_str(&p, "VIDA ");
	p = put_int(p, (int)player.hp);
	put_str(&p, "   INIMIGOS ");
	p = put_int(p, (int)enemies_left());
	*p = 0;
	xsdk_text_draw(30, 70, 2, 0xFFFFFFFF, line);
	if (player.hp <= 0.0f)
		xsdk_text_draw(380, 330, 4, 0xFFFF4040, "VOCE MORREU\nStart reinicia\nBack volta ao lobby");
	else if (player.won)
		xsdk_text_draw(300, 330, 4, 0xFF80FFFF, "VITORIA!\nStart reinicia\nBack volta ao lobby");
}

// ---------------------------------------------------------------------------------------------------------------
// Lobby: arte de fundo fixa (1280x720) + rotulos, barra de selecao, chama e brasas desenhados por cima.
// As coordenadas abaixo sao pixels de 1280x720, origem no canto superior esquerdo.

static const float CREAM[3] = { 0.90f, 0.84f, 0.74f };
static const float ONE3[3] = { 1.0f, 1.0f, 1.0f };

static float ndc_x(float px)
{
	return px / ((float)LOBBY_BG_W * 0.5f) - 1.0f;
}

static float ndc_y(float py)
{
	return 1.0f - py / ((float)LOBBY_BG_H * 0.5f);
}

// Um sprite do atlas centrado em (cx, cy), w por h pixels; no tamanho natural cai exatamente nos pixels.
static void add_sprite(Builder *b, uint32_t sprite, float cx, float cy, float w, float h, const float col[3])
{
	const LobbyRect r = lobby_rects[sprite];
	const float left = floorf(cx - w * 0.5f + 0.5f);
	const float top = floorf(cy - h * 0.5f + 0.5f);
	const float x0 = ndc_x(left);
	const float x1 = ndc_x(left + w);
	const float y1 = ndc_y(top);
	const float y0 = ndc_y(top + h);
	const float u0 = (float)r.x / (float)LOBBY_ATLAS_W;
	const float u1 = (float)(r.x + r.w) / (float)LOBBY_ATLAS_W;
	const float v0 = (float)r.y / (float)LOBBY_ATLAS_H;
	const float v1 = (float)(r.y + r.h) / (float)LOBBY_ATLAS_H;
	const float p[4][3] = { { x0, y1, 0.01f }, { x1, y1, 0.01f }, { x0, y0, 0.01f }, { x1, y0, 0.01f } };
	const float uv[4][2] = { { u0, v0 }, { u1, v0 }, { u0, v1 }, { u1, v1 } };
	add_quad_uv(b, p, uv, col);
}

static void add_sprite_natural(Builder *b, uint32_t sprite, float cx, float cy, const float col[3])
{
	add_sprite(b, sprite, cx, cy, (float)lobby_rects[sprite].w, (float)lobby_rects[sprite].h, col);
}

static float smooth01(float t)
{
	if (t < 0.0f)
		t = 0.0f;
	if (t > 1.0f)
		t = 1.0f;
	return t * t * (3.0f - 2.0f * t);
}

static void scale3(float out[3], const float in[3], float k)
{
	out[0] = in[0] * k;
	out[1] = in[1] * k;
	out[2] = in[2] * k;
}

static uint32_t fade_argb(uint32_t rgb, float k)
{
	if (k < 0.0f)
		k = 0.0f;
	if (k > 1.0f)
		k = 1.0f;
	const uint32_t r = (uint32_t)((float)((rgb >> 16) & 0xFF) * k);
	const uint32_t g = (uint32_t)((float)((rgb >> 8) & 0xFF) * k);
	const uint32_t bl = (uint32_t)((float)(rgb & 0xFF) * k);
	return 0xFF000000u | (r << 16) | (g << 8) | bl;
}

static void spawn_ember(Ember *e, bool scattered)
{
	e->x = LOBBY_FOGUEIRA_X + (rnd() - 0.5f) * 70.0f;
	e->y = LOBBY_FOGUEIRA_Y + 10.0f - (scattered ? rnd() * 260.0f : 0.0f);
	e->vx = 6.0f + rnd() * 26.0f;
	e->vy = -(26.0f + rnd() * 54.0f);
	e->max_life = 2.0f + rnd() * 3.5f;
	e->life = scattered ? e->max_life * rnd() : e->max_life;
	e->size = 2.0f + rnd() * 3.0f;
}

static void reset_embers(void)
{
	for (uint32_t i = 0; i < EMBERS; i++)
		spawn_ember(&embers[i], true);
}

static void update_embers(void)
{
	for (uint32_t i = 0; i < EMBERS; i++) {
		Ember *const e = &embers[i];
		e->life -= DT;
		if (e->life <= 0.0f) {
			spawn_ember(e, false);
			continue;
		}
		e->x += (e->vx + sinf(menu.time * 2.0f + (float)i) * 14.0f) * DT;
		e->y += e->vy * DT;
	}
}

// Passo de um eixo (-1, 0 ou 1) so quando ele muda: segurar o direcional nao pula varios itens.
static int32_t axis_step(int32_t *previous, int32_t now)
{
	const int32_t step = now != 0 && now != *previous ? now : 0;
	*previous = now;
	return step;
}

static void open_lobby(void)
{
	menu.screen = SCREEN_LOBBY;
	menu.selected = 0;
	menu.fade = 0.0f;
	menu.action = ACTION_NONE;
	menu.bar_y = LOBBY_JOGAR_CY - 3.0f;
}

static float lobby_item_y(int32_t index)
{
	static const float y[LOBBY_ITEMS] = { LOBBY_JOGAR_CY, LOBBY_CONFIG_CY, LOBBY_SAIR_CY };
	return y[index];
}

static void start_game(void)
{
	reset_game();
	menu.screen = SCREEN_GAME;
	menu.action = ACTION_NONE;
}

static void menu_update(const INPUT_STATE *input, uint16_t pressed)
{
	static int32_t previous_y;
	static int32_t previous_x;
	menu.time += DT;
	update_embers();
	if (menu.action != ACTION_NONE) {
		// Saindo do lobby: escurece e so entao age.
		menu.fade -= DT / 0.35f;
		if (menu.fade <= 0.0f) {
			menu.fade = 0.0f;
			if (menu.action == ACTION_PLAY)
				start_game();
		}
		return;
	}
	menu.fade += DT / 0.8f;
	if (menu.fade > 1.0f)
		menu.fade = 1.0f;
	const uint16_t held = (uint16_t)input->gamepad.buttons;
	const float ly = stick(input->gamepad.thumb_ly);
	const float lx = stick(input->gamepad.thumb_lx);
	int32_t now_y = 0;
	if ((held & INPUT_GAMEPAD_DPAD_UP) || ly > 0.6f)
		now_y = -1;
	else if ((held & INPUT_GAMEPAD_DPAD_DOWN) || ly < -0.6f)
		now_y = 1;
	int32_t now_x = 0;
	if ((held & INPUT_GAMEPAD_DPAD_LEFT) || lx < -0.6f)
		now_x = -1;
	else if ((held & INPUT_GAMEPAD_DPAD_RIGHT) || lx > 0.6f)
		now_x = 1;
	const int32_t step_y = axis_step(&previous_y, now_y);
	const int32_t step_x = axis_step(&previous_x, now_x);
	const bool confirm = (pressed & INPUT_GAMEPAD_A) || (pressed & INPUT_GAMEPAD_START);
	const bool back = (pressed & INPUT_GAMEPAD_B) != 0;
	if (menu.screen == SCREEN_LOBBY) {
		menu.selected = (menu.selected + step_y + (int32_t)LOBBY_ITEMS) % (int32_t)LOBBY_ITEMS;
		const float target = lobby_item_y(menu.selected) - 3.0f;
		menu.bar_y += (target - menu.bar_y) * 0.28f;
		if (pressed & INPUT_GAMEPAD_BACK) {
			menu.action = ACTION_QUIT;
		} else if (confirm) {
			if (menu.selected == 0) {
				menu.action = ACTION_PLAY;
			} else if (menu.selected == 1) {
				menu.screen = SCREEN_SETTINGS;
				menu.setting = 0;
			} else {
				menu.action = ACTION_QUIT;
			}
		}
		return;
	}
	// Configuracao: sensibilidade do olhar, olhar vertical invertido e voltar.
	menu.setting = (menu.setting + step_y + (int32_t)SETTINGS_ITEMS) % (int32_t)SETTINGS_ITEMS;
	if (menu.setting == 0) {
		look_sensitivity += step_x;
		if (look_sensitivity < (int32_t)SENS_MIN)
			look_sensitivity = SENS_MIN;
		if (look_sensitivity > (int32_t)SENS_MAX)
			look_sensitivity = SENS_MAX;
	} else if (menu.setting == 1) {
		if (step_x != 0 || confirm)
			look_inverted = !look_inverted;
	} else if (confirm) {
		menu.screen = SCREEN_LOBBY;
	}
	if (back)
		menu.screen = SCREEN_LOBBY;
	menu.bar_y += ((menu.screen == SCREEN_SETTINGS ? 262.0f + 75.0f * (float)menu.setting : lobby_item_y(menu.selected))
			      - menu.bar_y)
		* 0.4f;
}

static void build_menu(void)
{
	for (uint32_t k = 0; k < 3; k++)
		builder_reset(&menu_b[k]);
	Builder *const bg = &menu_b[0];
	Builder *const alpha = &menu_b[1];
	Builder *const add = &menu_b[2];
	const float f = smooth01(menu.fade);
	const bool settings = menu.screen == SCREEN_SETTINGS;
	float c[3];

	// Fundo: a arte inteira; nas configuracoes fica mais escura para o painel ler bem.
	{
		scale3(c, ONE3, f * (settings ? 0.5f : 1.0f));
		const float p[4][3] = { { -1, 1, 0.01f }, { 1, 1, 0.01f }, { -1, -1, 0.01f }, { 1, -1, 0.01f } };
		const float uv[4][2] = { { 0, 0 }, { 1, 0 }, { 0, 1 }, { 1, 1 } };
		add_quad_uv(bg, p, uv, c);
	}

	const float flicker = 0.85f + 0.15f * sinf(menu.time * 9.0f) * sinf(menu.time * 5.3f + 1.0f);
	// Brilho da fogueira, respirando.
	scale3(c, ONE3, f * 0.30f * flicker);
	add_sprite(add, LOBBY_SPR_BRILHO, LOBBY_FOGUEIRA_X, LOBBY_FOGUEIRA_Y, 260.0f * (0.95f + 0.05f * flicker),
		200.0f * (0.95f + 0.05f * flicker), c);
	for (uint32_t i = 0; i < EMBERS; i++) {
		const Ember *const e = &embers[i];
		const float life = e->life / e->max_life;
		const float k = f * smooth01(life * 3.0f) * (0.45f + 0.55f * life);
		scale3(c, ONE3, k);
		add_sprite(add, LOBBY_SPR_BRASA, e->x, e->y, e->size, e->size, c);
	}

	if (settings) {
		scale3(c, ONE3, f);
		add_sprite(alpha, LOBBY_SPR_PAINEL, 640.0f, 350.0f, 760.0f, 470.0f, c);
		scale3(c, CREAM, f);
		add_sprite_natural(alpha, LOBBY_SPR_CONFIG, 640.0f, 160.0f, c);
		scale3(c, ONE3, f);
		add_sprite(alpha, LOBBY_SPR_BARRA, 640.0f, menu.bar_y, 700.0f, 64.0f, c);
		return;
	}

	// Barra de selecao, com a chama acima dela.
	scale3(c, ONE3, f);
	add_sprite_natural(alpha, LOBBY_SPR_BARRA, LOBBY_JOGAR_CX, menu.bar_y, c);
	static const uint32_t labels[LOBBY_ITEMS] = { LOBBY_SPR_JOGAR, LOBBY_SPR_CONFIG, LOBBY_SPR_SAIR };
	const float cx[LOBBY_ITEMS] = { LOBBY_JOGAR_CX, LOBBY_CONFIG_CX, LOBBY_SAIR_CX };
	for (int32_t i = 0; i < (int32_t)LOBBY_ITEMS; i++) {
		scale3(c, CREAM, f * (i == menu.selected ? 1.12f : 0.80f));
		add_sprite_natural(alpha, labels[i], cx[i], lobby_item_y(i), c);
	}
	scale3(c, ONE3, f * flicker);
	const float bob = sinf(menu.time * 3.0f) * 1.5f;
	add_sprite(add, LOBBY_SPR_CHAMA, LOBBY_CHAMA_CX, menu.bar_y - (LOBBY_JOGAR_CY - 3.0f - LOBBY_CHAMA_CY) + bob,
		(float)lobby_rects[LOBBY_SPR_CHAMA].w * (0.94f + 0.12f * flicker),
		(float)lobby_rects[LOBBY_SPR_CHAMA].h * (0.94f + 0.12f * flicker), c);
}

static void draw_settings_text(void)
{
	if (!text_ok || menu.screen != SCREEN_SETTINGS)
		return;
	const float f = smooth01(menu.fade);
	char value[16];
	char *p = value;
	put_str(&p, "< ");
	p = put_int(p, look_sensitivity);
	put_str(&p, " >");
	*p = 0;
	const uint32_t on = fade_argb(0xFFF0E2C8, f);
	const uint32_t off = fade_argb(0xFFB8A98F, f);
	const int32_t y[SETTINGS_ITEMS] = { 262 - 20, 337 - 20, 412 - 20 };
	xsdk_text_draw(330, y[0], 2, menu.setting == 0 ? on : off, "Sensibilidade do olhar");
	xsdk_text_draw(850, y[0], 2, menu.setting == 0 ? on : off, value);
	xsdk_text_draw(330, y[1], 2, menu.setting == 1 ? on : off, "Inverter olhar vertical");
	xsdk_text_draw(850, y[1], 2, menu.setting == 1 ? on : off, look_inverted ? "Sim" : "N\xC3\xA3o");
	xsdk_text_draw(330, y[2], 2, menu.setting == 2 ? on : off, "Voltar");
	xsdk_text_draw(330, 500, 1, fade_argb(0xFF9A8C75, f), "Cima/baixo escolhe   Esquerda/direita ajusta   A confirma   B volta");
}

static void draw(const Matrix *mvp, uint32_t set, uint32_t address, uint32_t width, uint32_t height)
{
	static const Matrix identity = { { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 } };
	xsdk_gpu_set_target(width, height);
	xsdk_gpu_set_depth_stencil(&gfx.depth);
	xsdk_gpu_set_shaders(&gfx.vertex, &gfx.pixel);
	xsdk_built_shader_set_literals(&cave_vert);
	xsdk_built_shader_set_literals(&cave_frag);
	xsdk_gpu_set_texture(CAVE_FRAG_SAMPLER_0_0, &gfx.texture, &gfx.sampler);
	xsdk_gpu_set_vertex_constants(CAVE_VERT_PUSH, mvp->m, CAVE_VERT_PUSH_REGISTERS);
	draw_mesh(&gfx.world);
	draw_mesh(&gfx.dyn[set]);
	xsdk_gpu_set_vertex_constants(CAVE_VERT_PUSH, identity.m, CAVE_VERT_PUSH_REGISTERS);
	draw_mesh(&gfx.hud[set]);
	draw_text();
	xsdk_gpu_resolve(address, width, height, CLEAR_ARGB);
}

static void draw_menu(uint32_t set, uint32_t address, uint32_t width, uint32_t height)
{
	static const Matrix identity = { { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 } };
	xsdk_gpu_set_target(width, height);
	xsdk_gpu_set_shaders(&gfx.vertex, &gfx.pixel);
	xsdk_built_shader_set_literals(&cave_vert);
	xsdk_built_shader_set_literals(&cave_frag);
	xsdk_gpu_set_vertex_constants(CAVE_VERT_PUSH, identity.m, CAVE_VERT_PUSH_REGISTERS);
	xsdk_gpu_set_texture(CAVE_FRAG_SAMPLER_0_0, &gfx.lobby_bg, &gfx.clamp);
	draw_mesh(&gfx.menu_bg[set]);
	xsdk_gpu_set_texture(CAVE_FRAG_SAMPLER_0_0, &gfx.lobby_atlas, &gfx.clamp);
	xsdk_gpu_set_blend(&gfx.blend_alpha);
	draw_mesh(&gfx.menu_alpha[set]);
	xsdk_gpu_set_blend(&gfx.blend_add);
	draw_mesh(&gfx.menu_add[set]);
	xsdk_gpu_set_blend(&gfx.blend_off);
	draw_settings_text();
	xsdk_gpu_resolve(address, width, height, CLEAR_ARGB);
}

static bool make_mesh(Mesh *m, uint32_t verts, uint32_t inds)
{
	m->v = xsdk_gpu_alloc(verts * STRIDE_BYTES);
	m->i = xsdk_gpu_alloc(((inds * 2 + 3) / 4) * 4);
	if (!m->v || !m->i) {
		xsdk_log_write("caverna: xsdk_gpu_alloc falhou");
		return false;
	}
	return true;
}

static bool make_lobby_texture(XsdkTexture *t, uint32_t format, uint32_t width, uint32_t height, const void *texels,
	uint32_t row_bytes)
{
	const NTSTATUS status = xsdk_texture_create(t, format, width, height, 1, true);
	if (!NT_SUCCESS(status)) {
		xsdk_log_write("caverna: textura do lobby falhou: 0x%08X", (unsigned)status);
		return false;
	}
	xsdk_texture_upload(t, 0, texels, row_bytes);
	xsdk_gpu_invalidate(t->address, t->size_bytes);
	return true;
}

static bool make_lobby_assets(void)
{
	if (!make_lobby_texture(&gfx.lobby_bg, XSDK_FORMAT_R5G6B5, LOBBY_BG_W, LOBBY_BG_H, lobby_bg, LOBBY_BG_W * 2)
		|| !make_lobby_texture(&gfx.lobby_atlas, XSDK_FORMAT_A8R8G8B8, LOBBY_ATLAS_W, LOBBY_ATLAS_H, lobby_atlas,
			LOBBY_ATLAS_W * 4))
		return false;
	const XsdkSampler sampler = { .mag_filter = XSDK_FILTER_LINEAR,
		.min_filter = XSDK_FILTER_LINEAR,
		.mip_filter = XSDK_FILTER_POINT,
		.address_u = XSDK_ADDRESS_CLAMP,
		.address_v = XSDK_ADDRESS_CLAMP };
	xsdk_texture_sampler_state(&gfx.clamp, &sampler);
	const XsdkBlend off = { .color_source = XSDK_BLEND_ONE,
		.color_dest = XSDK_BLEND_ZERO,
		.color_op = XSDK_BLEND_OP_ADD,
		.alpha_source = XSDK_BLEND_ONE,
		.alpha_dest = XSDK_BLEND_ZERO,
		.alpha_op = XSDK_BLEND_OP_ADD,
		.write_mask = XSDK_WRITE_ALL };
	const XsdkBlend alpha = { .color_source = XSDK_BLEND_SRC_ALPHA,
		.color_dest = XSDK_BLEND_ONE_MINUS_SRC_ALPHA,
		.color_op = XSDK_BLEND_OP_ADD,
		.alpha_source = XSDK_BLEND_ONE,
		.alpha_dest = XSDK_BLEND_ZERO,
		.alpha_op = XSDK_BLEND_OP_ADD,
		.write_mask = XSDK_WRITE_ALL };
	const XsdkBlend add = { .color_source = XSDK_BLEND_SRC_ALPHA,
		.color_dest = XSDK_BLEND_ONE,
		.color_op = XSDK_BLEND_OP_ADD,
		.alpha_source = XSDK_BLEND_ONE,
		.alpha_dest = XSDK_BLEND_ZERO,
		.alpha_op = XSDK_BLEND_OP_ADD,
		.write_mask = XSDK_WRITE_ALL };
	xsdk_gpu_blend_state(&gfx.blend_off, &off);
	xsdk_gpu_blend_state(&gfx.blend_alpha, &alpha);
	xsdk_gpu_blend_state(&gfx.blend_add, &add);
	return true;
}

static bool make_gfx(void)
{
	NTSTATUS status = xsdk_shader_load(&gfx.vertex, cave_vert.container, cave_vert.container_bytes);
	if (NT_SUCCESS(status))
		status = xsdk_shader_load(&gfx.pixel, cave_frag.container, cave_frag.container_bytes);
	if (NT_SUCCESS(status))
		status = xsdk_shader_set_vertex_layout(
			&gfx.vertex, layout, sizeof layout / sizeof layout[0], (const uint32_t[]){ STRIDE_BYTES });
	if (!NT_SUCCESS(status)) {
		xsdk_log_write("caverna: shaders falharam: 0x%08X", (unsigned)status);
		return false;
	}
	const XsdkDepthStencil depth = { .depth_test = true, .depth_write = true, .depth_compare = XSDK_COMPARE_LESS_EQUAL };
	xsdk_gpu_depth_stencil_state(&gfx.depth, &depth);
	status = xsdk_texture_create(&gfx.texture, XSDK_FORMAT_A8R8G8B8, TEXTURE_SIZE, TEXTURE_SIZE, 1, true);
	if (!NT_SUCCESS(status)) {
		xsdk_log_write("caverna: xsdk_texture_create falhou: 0x%08X", (unsigned)status);
		return false;
	}
	static uint32_t texels[TEXTURE_SIZE][TEXTURE_SIZE];
	for (uint32_t y = 0; y < TEXTURE_SIZE; y++)
		for (uint32_t x = 0; x < TEXTURE_SIZE; x++)
			texels[y][x] = 0xFFFFFFFF;
	xsdk_texture_upload(&gfx.texture, 0, texels, sizeof texels[0]);
	xsdk_gpu_invalidate(gfx.texture.address, gfx.texture.size_bytes);
	const XsdkSampler sampler = { .mag_filter = XSDK_FILTER_LINEAR,
		.min_filter = XSDK_FILTER_LINEAR,
		.mip_filter = XSDK_FILTER_POINT,
		.address_u = XSDK_ADDRESS_WRAP,
		.address_v = XSDK_ADDRESS_WRAP };
	xsdk_texture_sampler_state(&gfx.sampler, &sampler);
	if (!make_lobby_assets())
		return false;
	if (!make_mesh(&gfx.world, STATIC_VERTS, STATIC_INDS))
		return false;
	for (uint32_t s = 0; s < SETS; s++) {
		if (!make_mesh(&gfx.dyn[s], DYN_VERTS, DYN_INDS) || !make_mesh(&gfx.hud[s], HUD_VERTS, HUD_INDS))
			return false;
		if (!make_mesh(&gfx.menu_bg[s], MENU_VERTS, MENU_INDS) || !make_mesh(&gfx.menu_alpha[s], MENU_VERTS, MENU_INDS)
			|| !make_mesh(&gfx.menu_add[s], MENU_VERTS, MENU_INDS))
			return false;
	}
	build_world();
	upload(&gfx.world, &world_b);
	return true;
}

static void run(uint32_t width, uint32_t height)
{
	uint16_t previous = 0;
	for (uint32_t frame = 0;; frame++) {
		INPUT_STATE input = { 0 };
		if (XamInputGetState(0, 0, &input) != ERROR_SUCCESS)
			memset(&input, 0, sizeof input);
		const uint16_t buttons = (uint16_t)input.gamepad.buttons;
		uint16_t pressed = (uint16_t)(buttons & ~previous);
		previous = buttons;
		if (menu.screen == SCREEN_GAME && (pressed & INPUT_GAMEPAD_BACK)) {
			open_lobby();
			pressed &= (uint16_t)~INPUT_GAMEPAD_BACK;
		}
		if (menu.screen == SCREEN_GAME) {
			update(&input, pressed);
		} else {
			menu_update(&input, pressed);
			if (menu.action == ACTION_QUIT && menu.fade <= 0.0f)
				break;
		}
		const uint32_t set = frame % SETS;
		const bool in_game = menu.screen == SCREEN_GAME;
		if (in_game) {
			build_dynamic();
			build_hud();
			upload(&gfx.dyn[set], &dyn_b);
			upload(&gfx.hud[set], &hud_b);
		} else {
			build_menu();
			upload(&gfx.menu_bg[set], &menu_b[0]);
			upload(&gfx.menu_alpha[set], &menu_b[1]);
			upload(&gfx.menu_add[set], &menu_b[2]);
		}
		uint32_t address;
		const NTSTATUS status = xsdk_present_begin(&address, BEGIN_TIMEOUT_MS);
		if (!NT_SUCCESS(status)) {
			xsdk_log_write("caverna: xsdk_present_begin falhou: 0x%08X", (unsigned)status);
			return;
		}
		if (in_game) {
			const Matrix mvp = camera_matrix(&player, (float)width / (float)height);
			draw(&mvp, set, address, width, height);
		} else {
			draw_menu(set, address, width, height);
		}
		xsdk_present_end();
	}
}

int main(void)
{
	xsdk_log_write("caverna: lobby (Jogar/Configuracao/Sair); camera terceira pessoa; analogico esquerdo anda, direito controla camera, A pula, X/RT ataca, Start reinicia, Back volta ao lobby");
	const NTSTATUS splash = xsdk_splash_show(SPLASH_MS);
	if (!NT_SUCCESS(splash))
		xsdk_log_write("caverna: xsdk_splash_show falhou: 0x%08X", (unsigned)splash);
	NTSTATUS status = xsdk_gpu_open();
	if (!NT_SUCCESS(status)) {
		xsdk_log_write("caverna: xsdk_gpu_open falhou: 0x%08X", (unsigned)status);
		return 1;
	}
	if (!make_gfx())
		return 1;
	reset_game();
	reset_embers();
	text_ok = NT_SUCCESS(xsdk_text_open());
	if (!text_ok)
		xsdk_log_write("caverna: xsdk_text_open falhou, sem texto");
	uint32_t width = 0;
	uint32_t height = 0;
	status = xsdk_present_open(XSDK_DISPLAY_720P, BUFFERS, SWAP_INTERVAL, &width, &height);
	if (!NT_SUCCESS(status)) {
		xsdk_log_write("caverna: xsdk_present_open falhou: 0x%08X", (unsigned)status);
		return 1;
	}
	run(width, height);
	xsdk_present_close();
	if (text_ok)
		xsdk_text_close();
	xsdk_texture_free(&gfx.lobby_atlas);
	xsdk_texture_free(&gfx.lobby_bg);
	xsdk_texture_free(&gfx.texture);
	xsdk_shader_free(&gfx.pixel);
	xsdk_shader_free(&gfx.vertex);
	status = xsdk_gpu_close();
	if (!NT_SUCCESS(status))
		xsdk_log_write("caverna: xsdk_gpu_close falhou: 0x%08X", (unsigned)status);
	xsdk_log_write("caverna: fim");
	return 0;
}
