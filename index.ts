/**
 * pi-oracle — consult named "oracle" models from within a pi session.
 *
 * An oracle is a named, configured model (usually stronger than the one
 * driving the session) that answers a single, self-contained, stateless
 * question. Example setup (see oracles.json.example):
 *
 *   ~/.pi/agent/oracles.json
 *   {
 *     "default": "oracle",
 *     "oracles": {
 *       "oracle": { "model": "openai/gpt-5.6-sol-xhigh", "reasoning": "high" },
 *       "yoda":   { "model": "moonshotai/kimi-k3-max", "description": "Wisdom" }
 *     }
 *   }
 *
 * Provides:
 *   - `oracle` tool: the agent calls it to consult an oracle by name
 *   - `/oracles`: list oracles and pick the session default
 *   - `/oracle-add <name> <provider/model> [description...]`
 *   - `/oracle-remove <name>`
 */

import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import type { AgentToolResult } from "@earendil-works/pi-agent-core";
import {
	streamSimple,
	type Api,
	type AssistantMessage,
	type Context as LlmContext,
	type Model,
	type ThinkingLevel,
} from "@earendil-works/pi-ai";
import {
	CONFIG_DIR_NAME,
	type ExtensionAPI,
	type ExtensionContext,
	getAgentDir,
	getMarkdownTheme,
} from "@earendil-works/pi-coding-agent";
import { Container, Markdown, Spacer, Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

const THINKING_LEVELS: readonly ThinkingLevel[] = ["minimal", "low", "medium", "high", "xhigh", "max"];

interface OracleConfig {
	/** "provider/model-id" or just "model-id" (if unique across providers). */
	model: string;
	/** Shown in tool description and /oracles. */
	description?: string;
	/** Reasoning effort for reasoning-capable models. */
	reasoning?: ThinkingLevel;
	/** Override the default oracle system prompt. */
	systemPrompt?: string;
	maxTokens?: number;
	temperature?: number;
}

interface OraclesFile {
	default?: string;
	oracles?: Record<string, OracleConfig>;
}

interface MergedOracles {
	defaultName?: string;
	oracles: Record<string, OracleConfig>;
}

/** In-memory cache, refreshed on session_start, after config commands, and per consultation. */
let cached: MergedOracles = { oracles: {} };
/** Session-scoped default chosen via /oracles. Reset on session_start. */
let sessionDefaultOverride: string | undefined;

function globalConfigPath(): string {
	return join(getAgentDir(), "oracles.json");
}

async function readOraclesFile(path: string): Promise<OraclesFile> {
	try {
		const raw = await readFile(path, "utf8");
		const parsed = JSON.parse(raw) as OraclesFile;
		const oracles: Record<string, OracleConfig> = {};
		for (const [name, cfg] of Object.entries(parsed.oracles ?? {})) {
			if (!cfg || typeof cfg.model !== "string" || !cfg.model.trim()) continue;
			oracles[name] = {
				...cfg,
				reasoning: THINKING_LEVELS.includes(cfg.reasoning as ThinkingLevel)
					? (cfg.reasoning as ThinkingLevel)
					: undefined,
			};
		}
		return { default: parsed.default, oracles };
	} catch {
		return { oracles: {} };
	}
}

async function loadConfig(ctx: ExtensionContext): Promise<MergedOracles> {
	const globalCfg = await readOraclesFile(globalConfigPath());
	let merged: MergedOracles = {
		defaultName: globalCfg.default,
		oracles: { ...globalCfg.oracles },
	};

	// Project-local oracles (repo-controlled) only for trusted projects.
	if (ctx.isProjectTrusted()) {
		const projectCfg = await readOraclesFile(join(ctx.cwd, CONFIG_DIR_NAME, "oracles.json"));
		if (projectCfg.oracles && Object.keys(projectCfg.oracles).length > 0) {
			merged.oracles = { ...merged.oracles, ...projectCfg.oracles };
			if (projectCfg.default) merged.defaultName = projectCfg.default;
		}
	}

	cached = merged;
	return merged;
}

function effectiveDefaultName(): string | undefined {
	if (sessionDefaultOverride && cached.oracles[sessionDefaultOverride]) return sessionDefaultOverride;
	if (cached.defaultName && cached.oracles[cached.defaultName]) return cached.defaultName;
	if (cached.oracles.oracle) return "oracle";
	return Object.keys(cached.oracles)[0];
}

function oracleListText(): string {
	const def = effectiveDefaultName();
	const names = Object.keys(cached.oracles);
	if (names.length === 0) return "none configured";
	return names
		.map((n) => `"${n}" (${cached.oracles[n].model}${n === def ? ", default" : ""})`)
		.join(", ");
}

// ---------------------------------------------------------------------------
// Oracle consultation
// ---------------------------------------------------------------------------

const DEFAULT_SYSTEM_PROMPT = [
	"You are the Oracle — a senior staff engineer consulted by an AI coding agent working in a separate session.",
	"You receive one self-contained question, optionally with files attached, and answer it in a single response.",
	"You have no tools and no access to the agent's session beyond what is included below.",
	"",
	"Guidelines:",
	"- Give direct, specific, actionable answers. Reference concrete code, APIs, and file names from the provided context.",
	"- Prefer a clear recommendation over a survey of options. Mention alternatives only when they genuinely matter.",
	"- Include minimal, complete code snippets when they clarify the answer.",
	"- If the question is underspecified, state your assumptions and answer for the most likely case.",
	"- If the premise looks wrong, say so and explain why.",
].join("\n");

const MAX_FILE_BYTES = 32 * 1024;
const MAX_TOTAL_FILE_BYTES = 128 * 1024;
const UPDATE_THROTTLE_MS = 100;

interface UsageStats {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	cost: number;
	totalTokens: number;
}

interface OracleDetails {
	oracle: string;
	model: string;
	query: string;
	files: string[];
	answer: string;
	thinking: string;
	usage?: UsageStats;
	durationMs?: number;
}

function formatTokens(count: number): string {
	if (count < 1000) return count.toString();
	if (count < 10000) return `${(count / 1000).toFixed(1)}k`;
	if (count < 1000000) return `${Math.round(count / 1000)}k`;
	return `${(count / 1000000).toFixed(1)}M`;
}

function formatUsage(usage?: UsageStats, durationMs?: number): string {
	if (!usage) return "";
	const parts: string[] = [];
	if (usage.input) parts.push(`↑${formatTokens(usage.input)}`);
	if (usage.output) parts.push(`↓${formatTokens(usage.output)}`);
	if (usage.cacheRead) parts.push(`R${formatTokens(usage.cacheRead)}`);
	if (usage.cacheWrite) parts.push(`W${formatTokens(usage.cacheWrite)}`);
	if (usage.cost) parts.push(`$${usage.cost.toFixed(4)}`);
	if (durationMs) parts.push(`${(durationMs / 1000).toFixed(1)}s`);
	return parts.join(" ");
}

function resolveModel(ctx: ExtensionContext, modelRef: string): Model<Api> {
	const slash = modelRef.indexOf("/");
	if (slash > 0) {
		const provider = modelRef.slice(0, slash);
		const id = modelRef.slice(slash + 1);
		const model = ctx.modelRegistry.find(provider, id);
		if (model) return model;
		throw new Error(
			`Model "${modelRef}" not found. Check the provider/id against \`pi --list-models\` or your models.json.`,
		);
	}
	const matches = ctx.modelRegistry.getAll().filter((m) => m.id === modelRef);
	if (matches.length === 1) return matches[0];
	if (matches.length > 1) {
		const providers = matches.map((m) => m.provider).join(", ");
		throw new Error(`Model id "${modelRef}" is ambiguous (providers: ${providers}). Use "provider/id" instead.`);
	}
	throw new Error(`Model "${modelRef}" not found. Check \`pi --list-models\` or your models.json.`);
}

async function buildFileContext(cwd: string, paths: string[]): Promise<{ text: string; loaded: string[] }> {
	const chunks: string[] = [];
	const loaded: string[] = [];
	let total = 0;

	for (const rawPath of paths) {
		// Some models prefix paths with @; normalize like the built-in tools.
		const cleaned = rawPath.startsWith("@") ? rawPath.slice(1) : rawPath;
		const abs = resolve(cwd, cleaned);
		let content: string;
		try {
			content = await readFile(abs, "utf8");
		} catch (err) {
			chunks.push(`--- ${cleaned} ---\n[Could not read file: ${err instanceof Error ? err.message : String(err)}]`);
			continue;
		}
		if (total >= MAX_TOTAL_FILE_BYTES) {
			chunks.push(`--- ${cleaned} ---\n[Skipped: total attachment budget exhausted]`);
			continue;
		}
		let truncated = false;
		if (Buffer.byteLength(content, "utf8") > MAX_FILE_BYTES) {
			content = content.slice(0, MAX_FILE_BYTES);
			truncated = true;
		}
		const remaining = MAX_TOTAL_FILE_BYTES - total;
		if (Buffer.byteLength(content, "utf8") > remaining) {
			content = content.slice(0, remaining);
			truncated = true;
		}
		total += Buffer.byteLength(content, "utf8");
		const lang = cleaned.includes(".") ? cleaned.split(".").pop() : "";
		chunks.push(
			`--- ${cleaned}${truncated ? " (truncated)" : ""} ---\n\`\`\`${lang}\n${content}\n\`\`\``,
		);
		loaded.push(cleaned);
	}

	return { text: chunks.join("\n\n"), loaded };
}

async function consultOracle(
	ctx: ExtensionContext,
	signal: AbortSignal | undefined,
	onUpdate: ((partial: AgentToolResult<OracleDetails>) => void) | undefined,
	oracleName: string,
	cfg: OracleConfig,
	query: string,
	files: string[],
): Promise<OracleDetails> {
	const model = resolveModel(ctx, cfg.model);
	const modelLabel = `${model.provider}/${model.id}`;

	const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
	if (!auth.ok) {
		throw new Error(
			`Oracle "${oracleName}" (${modelLabel}): ${auth.error}. Run /login to authenticate or configure an API key for provider "${model.provider}".`,
		);
	}

	const { text: fileContext, loaded } = await buildFileContext(ctx.cwd, files);

	const userText = [
		"<question>",
		query,
		"</question>",
		fileContext ? `\n<attached-files>\n${fileContext}\n</attached-files>` : "",
	]
		.filter(Boolean)
		.join("\n");

	const llmContext: LlmContext = {
		systemPrompt: cfg.systemPrompt?.trim() ? cfg.systemPrompt : DEFAULT_SYSTEM_PROMPT,
		messages: [{ role: "user", content: userText, timestamp: Date.now() }],
	};

	const details: OracleDetails = {
		oracle: oracleName,
		model: modelLabel,
		query,
		files: loaded,
		answer: "",
		thinking: "",
	};

	const startedAt = Date.now();
	let lastUpdate = 0;
	const emitUpdate = (force = false) => {
		if (!onUpdate) return;
		const now = Date.now();
		if (!force && now - lastUpdate < UPDATE_THROTTLE_MS) return;
		lastUpdate = now;
		onUpdate({
			content: [{ type: "text", text: details.answer || "(consulting the oracle...)" }],
			details: { ...details },
		});
	};

	const stream = streamSimple(model, llmContext, {
		apiKey: auth.apiKey,
		headers: auth.headers,
		env: auth.env,
		signal,
		reasoning: cfg.reasoning,
		maxTokens: cfg.maxTokens,
		temperature: cfg.temperature,
	});

	for await (const event of stream) {
		if (event.type === "text_delta") {
			details.answer += event.delta;
			emitUpdate();
		} else if (event.type === "thinking_delta") {
			details.thinking += event.delta;
		}
	}

	const final: AssistantMessage = await stream.result();
	details.durationMs = Date.now() - startedAt;

	if (final.stopReason === "error" || final.stopReason === "aborted") {
		throw new Error(
			`Oracle "${oracleName}" (${modelLabel}) ${final.stopReason === "aborted" ? "was aborted" : "failed"}: ${final.errorMessage ?? "unknown error"}`,
		);
	}

	if (!details.answer) {
		for (const part of final.content) {
			if (part.type === "text") details.answer += part.text;
		}
	}
	if (!details.answer.trim()) {
		throw new Error(`Oracle "${oracleName}" (${modelLabel}) returned an empty response.`);
	}

	details.usage = {
		input: final.usage.input,
		output: final.usage.output,
		cacheRead: final.usage.cacheRead,
		cacheWrite: final.usage.cacheWrite,
		cost: final.usage.cost?.total ?? 0,
		totalTokens: final.usage.totalTokens ?? 0,
	};
	emitUpdate(true);
	return details;
}

// ---------------------------------------------------------------------------
// Tool registration (re-registered whenever config changes to refresh the
// description with current oracle names)
// ---------------------------------------------------------------------------

function registerOracleTool(pi: ExtensionAPI) {
	const def = effectiveDefaultName();
	const names = Object.keys(cached.oracles);
	const available =
		names.length === 0
			? "No oracles configured yet — create ~/.pi/agent/oracles.json or run /oracle-add."
			: `Available oracles: ${names
					.map((n) => {
						const c = cached.oracles[n];
						const desc = c.description ? ` — ${c.description}` : "";
						return `"${n}" (${c.model}${n === def ? ", default" : ""})${desc}`;
					})
					.join("; ")}.`;

	pi.registerTool({
		name: "oracle",
		label: "Oracle",
		description: [
			"Consult a named oracle — a (usually stronger) model that answers one self-contained, stateless question.",
			"Use it for hard design decisions, tricky debugging, code review, or a second opinion.",
			"The oracle cannot see this session: make the query fully self-contained and attach relevant files via the files parameter.",
			available,
		].join(" "),
		promptSnippet: "Consult a named oracle model for expert advice on hard problems",
		promptGuidelines: [
			"Use the oracle tool when the user asks to consult an oracle (by name, e.g. yoda) or when you are stuck and want a stronger model's advice.",
			"Make oracle tool queries self-contained: include all relevant context in the query or attach files via its files parameter, since the oracle has no session access.",
		],
		parameters: Type.Object({
			query: Type.String({
				description:
					"Self-contained question for the oracle. Include all context it needs: problem statement, relevant code, constraints, what you already tried.",
			}),
			oracle: Type.Optional(
				Type.String({ description: `Named oracle to consult. Omit to use the default. ${available}` }),
			),
			files: Type.Optional(
				Type.Array(Type.String(), {
					description: "File paths (relative to cwd) to attach as context for the oracle.",
				}),
			),
		}),

		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			// Refresh config so edits to oracles.json apply without /reload.
			await loadConfig(ctx);

			if (Object.keys(cached.oracles).length === 0) {
				throw new Error(
					"No oracles configured. Create ~/.pi/agent/oracles.json (see oracles.json.example) or run /oracle-add <name> <provider/model>.",
				);
			}

			const name = params.oracle ?? effectiveDefaultName();
			if (!name || !cached.oracles[name]) {
				throw new Error(`Unknown oracle "${params.oracle}". Available: ${oracleListText()}.`);
			}

			const details = await consultOracle(
				ctx,
				signal,
				onUpdate,
				name,
				cached.oracles[name],
				params.query,
				params.files ?? [],
			);

			const header = `Oracle "${name}" (${details.model}) says:\n\n`;
			return {
				content: [{ type: "text", text: header + details.answer }],
				details,
			};
		},

		renderCall(args, theme, _context) {
			const name = args.oracle || effectiveDefaultName() || "...";
			const query = (args.query as string) || "...";
			const preview = query.length > 80 ? `${query.slice(0, 80)}...` : query;
			let text =
				theme.fg("toolTitle", theme.bold("oracle ")) +
				theme.fg("accent", name) +
				(args.files?.length ? theme.fg("dim", ` +${args.files.length} file(s)`) : "");
			text += `\n  ${theme.fg("dim", preview)}`;
			return new Text(text, 0, 0);
		},

		renderResult(result, { expanded }, theme, _context) {
			const details = result.details as OracleDetails | undefined;
			if (!details) {
				const text = result.content[0];
				return new Text(text?.type === "text" ? text.text : "(no output)", 0, 0);
			}

			const icon = theme.fg("success", "✓");
			const usageStr = formatUsage(details.usage, details.durationMs);

			if (expanded) {
				const container = new Container();
				container.addChild(
					new Text(
						`${icon} ${theme.fg("toolTitle", theme.bold(details.oracle))}${theme.fg("muted", ` (${details.model})`)}`,
						0,
						0,
					),
				);
				container.addChild(new Spacer(1));
				container.addChild(new Text(theme.fg("muted", "─── Question ───"), 0, 0));
				container.addChild(new Text(theme.fg("dim", details.query), 0, 0));
				if (details.files.length > 0) {
					container.addChild(new Text(theme.fg("dim", `Attached: ${details.files.join(", ")}`), 0, 0));
				}
				container.addChild(new Spacer(1));
				container.addChild(new Text(theme.fg("muted", "─── Answer ───"), 0, 0));
				container.addChild(new Markdown(details.answer.trim(), 0, 0, getMarkdownTheme()));
				if (usageStr) {
					container.addChild(new Spacer(1));
					container.addChild(new Text(theme.fg("dim", usageStr), 0, 0));
				}
				return container;
			}

			const lines = details.answer.trim().split("\n");
			const shown = lines.slice(0, 8);
			let text =
				`${icon} ${theme.fg("toolTitle", theme.bold(details.oracle))}${theme.fg("muted", ` (${details.model})`)}\n` +
				shown.map((l) => theme.fg("toolOutput", l)).join("\n");
			if (lines.length > shown.length) text += `\n${theme.fg("muted", `(Ctrl+O to expand, ${lines.length - shown.length} more lines)`)}`;
			if (usageStr) text += `\n${theme.fg("dim", usageStr)}`;
			return new Text(text, 0, 0);
		},
	});
}

// ---------------------------------------------------------------------------
// Extension entry
// ---------------------------------------------------------------------------

export default function (pi: ExtensionAPI) {
	registerOracleTool(pi);

	pi.on("session_start", async (_event, ctx) => {
		sessionDefaultOverride = undefined;
		await loadConfig(ctx);
		registerOracleTool(pi);

		if (Object.keys(cached.oracles).length === 0) {
			ctx.ui.notify(
				`pi-oracle: no oracles configured. Create ${globalConfigPath()} or run /oracle-add <name> <provider/model>.`,
				"info",
			);
		}
	});

	pi.registerCommand("oracles", {
		description: "List configured oracles and pick the session default",
		handler: async (_args, ctx) => {
			await loadConfig(ctx);
			const names = Object.keys(cached.oracles);
			if (names.length === 0) {
				ctx.ui.notify(
					`No oracles configured. Create ${globalConfigPath()} or run /oracle-add <name> <provider/model>.`,
					"info",
				);
				return;
			}

			const def = effectiveDefaultName();
			if (!ctx.hasUI) {
				ctx.ui.notify(`Oracles: ${oracleListText()}`, "info");
				return;
			}

			const display = new Map<string, string>();
			const options = names.map((n) => {
				const cfg = cached.oracles[n];
				let resolved = "";
				try {
					const m = resolveModel(ctx, cfg.model);
					resolved = `${m.provider}/${m.id}`;
				} catch {
					resolved = `⚠ ${cfg.model} (not found)`;
				}
				const label = `${n === def ? "● " : "○ "}${n} — ${resolved}${cfg.description ? ` — ${cfg.description}` : ""}`;
				display.set(label, n);
				return label;
			});

			const choice = await ctx.ui.select("Oracles (select to make session default)", options);
			const chosen = choice ? display.get(choice) : undefined;
			if (chosen) {
				sessionDefaultOverride = chosen;
				registerOracleTool(pi);
				ctx.ui.notify(`Default oracle for this session: "${chosen}" (${cached.oracles[chosen].model})`, "info");
			}
		},
	});

	pi.registerCommand("oracle-add", {
		description: "Add or update a named oracle: /oracle-add <name> <provider/model> [description...]",
		handler: async (args, ctx) => {
			const parts = args.trim().split(/\s+/).filter(Boolean);
			if (parts.length < 2) {
				ctx.ui.notify("Usage: /oracle-add <name> <provider/model> [description...]", "error");
				return;
			}
			const [name, model, ...descParts] = parts;
			if (!/^[a-z][a-z0-9_-]*$/i.test(name)) {
				ctx.ui.notify(`Invalid oracle name "${name}". Use letters, digits, - and _.`, "error");
				return;
			}

			const path = globalConfigPath();
			const file = await readOraclesFile(path);
			file.oracles = { ...file.oracles, [name]: { model, description: descParts.join(" ") || undefined } };
			await mkdir(getAgentDir(), { recursive: true });
			await writeFile(
				path,
				JSON.stringify({ default: file.default ?? name, oracles: file.oracles }, null, 2) + "\n",
				"utf8",
			);

			await loadConfig(ctx);
			registerOracleTool(pi);

			let warning = "";
			try {
				resolveModel(ctx, model);
			} catch (err) {
				warning = ` Warning: ${err instanceof Error ? err.message : String(err)}`;
			}
			ctx.ui.notify(`Oracle "${name}" saved (${model}).${warning}`, warning ? "warning" : "info");
		},
	});

	pi.registerCommand("oracle-remove", {
		description: "Remove a named oracle from the global config: /oracle-remove <name>",
		handler: async (args, ctx) => {
			const name = args.trim();
			if (!name) {
				ctx.ui.notify("Usage: /oracle-remove <name>", "error");
				return;
			}
			const path = globalConfigPath();
			const file = await readOraclesFile(path);
			if (!file.oracles?.[name]) {
				ctx.ui.notify(`Oracle "${name}" not found in ${path}. Current: ${oracleListText()}.`, "error");
				return;
			}
			delete file.oracles[name];
			if (file.default === name) file.default = Object.keys(file.oracles)[0];
			await writeFile(
				path,
				JSON.stringify({ default: file.default, oracles: file.oracles }, null, 2) + "\n",
				"utf8",
			);

			if (sessionDefaultOverride === name) sessionDefaultOverride = undefined;
			await loadConfig(ctx);
			registerOracleTool(pi);
			ctx.ui.notify(`Oracle "${name}" removed. Remaining: ${oracleListText()}.`, "info");
		},
	});
}
