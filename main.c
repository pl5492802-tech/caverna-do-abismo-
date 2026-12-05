// Caverna do Abismo 3D (port para Xbox 360 com xsdk): caverna de gelo, andar, pular, atacar e vencer os inimigos.
// Controles: analogico esquerdo anda, direito olha, A pula, X ou RT ataca, Start reinicia, Back sai.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "cave_shaders.h"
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
};

static const int32_t STICK_DEAD_ZONE = 8000;
static const float DT = 1.0f / 60.0f;
static const float ARENA = 40.0f;
static const float CAVE_HEIGHT = 12.0f;
static const float FIELD_OF_VIEW = 1.2f;
static const float NEAR = 0.1f;
static const float FAR = 120.0f;
static const float PLAYER_RADIUS = 0.45f;
static const float EYE = 1.7f;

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
	float x, y, z, vy, yaw, pitch, hp, attack, cooldown;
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
} Gfx;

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
	const Matrix move = { { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -p->x, -(p->y + EYE), -p->z, 1 } };
	const float cp = cosf(-p->pitch);
	const float sp = sinf(-p->pitch);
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
	player.yaw -= stick(input->gamepad.thumb_rx) * 2.6f * DT;
	player.pitch += stick(input->gamepad.thumb_ry) * 1.8f * DT;
	if (player.pitch > 1.2f)
		player.pitch = 1.2f;
	if (player.pitch < -1.2f)
		player.pitch = -1.2f;
	const float sy = sinf(player.yaw);
	const float cy = cosf(player.yaw);
	const float fwd_x = -sy;
	const float fwd_z = -cy;
	const float speed = input->gamepad.buttons & INPUT_GAMEPAD_LEFT_THUMB ? 9.0f : 6.0f;
	player.x += (fwd_x * ly + cy * lx) * speed * DT;
	player.z += (fwd_z * ly - sy * lx) * speed * DT;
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
	builder_reset(&dyn_b);
	for (uint32_t i = 0; i < ENEMIES; i++) {
		const Enemy *const e = &enemies[i];
		if (!e->alive)
			continue;
		add_box(&dyn_b, e->x, 0.8f, e->z, 0.45f, 0.8f, 0.45f, e->flash > 0.0f ? flash_c : body_c);
		add_box(&dyn_b, e->x, 1.95f, e->z, 0.3f, 0.3f, 0.3f, e->flash > 0.0f ? flash_c : head_c);
	}
	if (player.attack > 0.0f)
		add_box(&dyn_b, player.x - sinf(player.yaw) * 1.6f, player.y + 1.2f, player.z - cosf(player.yaw) * 1.6f,
			0.5f, 0.08f, 0.5f, slash_c);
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
		xsdk_text_draw(380, 330, 4, 0xFFFF4040, "VOCE MORREU\nStart reinicia");
	else if (player.won)
		xsdk_text_draw(300, 330, 4, 0xFF80FFFF, "VITORIA!\nStart reinicia");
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
	if (!make_mesh(&gfx.world, STATIC_VERTS, STATIC_INDS))
		return false;
	for (uint32_t s = 0; s < SETS; s++)
		if (!make_mesh(&gfx.dyn[s], DYN_VERTS, DYN_INDS) || !make_mesh(&gfx.hud[s], HUD_VERTS, HUD_INDS))
			return false;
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
		if (buttons & INPUT_GAMEPAD_BACK)
			break;
		const uint16_t pressed = (uint16_t)(buttons & ~previous);
		previous = buttons;
		update(&input, pressed);
		const uint32_t set = frame % SETS;
		build_dynamic();
		build_hud();
		upload(&gfx.dyn[set], &dyn_b);
		upload(&gfx.hud[set], &hud_b);
		uint32_t address;
		const NTSTATUS status = xsdk_present_begin(&address, BEGIN_TIMEOUT_MS);
		if (!NT_SUCCESS(status)) {
			xsdk_log_write("caverna: xsdk_present_begin falhou: 0x%08X", (unsigned)status);
			return;
		}
		const Matrix mvp = camera_matrix(&player, (float)width / (float)height);
		draw(&mvp, set, address, width, height);
		xsdk_present_end();
	}
}

int main(void)
{
	xsdk_log_write("caverna: analogico esquerdo anda, direito olha, A pula, X/RT ataca, Start reinicia, Back sai");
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
	xsdk_texture_free(&gfx.texture);
	xsdk_shader_free(&gfx.pixel);
	xsdk_shader_free(&gfx.vertex);
	status = xsdk_gpu_close();
	if (!NT_SUCCESS(status))
		xsdk_log_write("caverna: xsdk_gpu_close falhou: 0x%08X", (unsigned)status);
	xsdk_log_write("caverna: fim");
	return 0;
}
