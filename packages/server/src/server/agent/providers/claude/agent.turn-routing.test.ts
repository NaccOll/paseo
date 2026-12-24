import type { CanUseTool } from "@anthropic-ai/claude-agent-sdk";
import { afterEach, describe, expect, test, vi } from "vitest";

import { createTestLogger } from "../../../../test-utils/test-logger.js";
import {
  AgentTurnStartCanceledError,
  type AgentSession,
  type AgentStreamEvent,
} from "../../agent-sdk-types.js";
import { ClaudeAgentClient } from "./agent.js";
import type { ClaudeQueryInput } from "./query.js";

const SESSION_ID = "turn-routing-session";

/**
 * Claude Code's side of the SDK stream. Tests emit frames in the order real Claude Code sends them:
 * a prompt is queued, started, answered by one result, then completed or cancelled.
 */
class FakeClaude {
  readonly prompts: Array<{ text: string; uuid: string }> = [];
  readonly interrupt = vi.fn(async () => undefined);
  readonly cancelAsyncMessage = vi.fn(async (_uuid: string) => false);
  canUseTool: CanUseTool | undefined;
  finishBoot: () => void = () => {};
  private readonly booted: Promise<void>;
  private readonly frames: unknown[] = [];
  private wake: () => void = () => {};
  private ended = false;

  constructor(options: { slowBoot?: boolean } = {}) {
    this.booted = new Promise((resolve) => {
      this.finishBoot = resolve;
    });
    if (!options.slowBoot) this.finishBoot();
  }

  readonly queryFactory = ({ prompt, options }: ClaudeQueryInput) => {
    this.canUseTool = options?.canUseTool;
    void this.readPrompts(prompt as AsyncIterable<Record<string, unknown>>);
    const stream = this.stream();
    return Object.assign(stream, {
      interrupt: this.interrupt,
      cancelAsyncMessage: this.cancelAsyncMessage,
      initializationResult: () => this.booted,
      close: () => this.end(),
      setPermissionMode: async () => undefined,
      setModel: async () => undefined,
      supportedModels: async () => [],
      supportedCommands: async () => [],
    }) as never;
  };

  emit(...frames: unknown[]): void {
    this.frames.push(...frames);
    this.wake();
  }

  lifecycle(text: string, state: "queued" | "started" | "completed" | "cancelled"): unknown {
    const prompt = this.prompts.find((candidate) => candidate.text === text);
    if (!prompt) throw new Error(`Claude never received ${text}`);
    return { type: "command_lifecycle", command_uuid: prompt.uuid, state };
  }

  async received(text: string): Promise<void> {
    await vi.waitFor(() => expect(this.prompts.map((prompt) => prompt.text)).toContain(text));
  }

  private end(): void {
    this.ended = true;
    this.wake();
  }

  private async readPrompts(input: AsyncIterable<Record<string, unknown>>): Promise<void> {
    for await (const message of input) {
      const content = (message.message as { content: Array<{ text: string }> }).content;
      this.prompts.push({ text: content[0].text, uuid: String(message.uuid) });
    }
  }

  private async *stream(): AsyncGenerator<unknown> {
    while (!this.ended) {
      const frame = this.frames.shift();
      if (frame !== undefined) {
        yield frame;
        continue;
      }
      await new Promise<void>((resolve) => {
        this.wake = resolve;
      });
    }
  }
}

const init = {
  type: "system",
  subtype: "init",
  session_id: SESSION_ID,
  permissionMode: "default",
  model: "opus",
};
const idle = {
  type: "system",
  subtype: "session_state_changed",
  state: "idle",
  session_id: SESSION_ID,
};
const success = {
  type: "result",
  subtype: "success",
  usage: { input_tokens: 1, cache_read_input_tokens: 0, output_tokens: 1 },
  total_cost_usd: 0,
  session_id: SESSION_ID,
};
const stoppedBeforePromptCheck = {
  ...success,
  subtype: "error_during_execution",
  is_error: true,
  errors: ["prompt_check: the turn was stopped before its prompt was checked"],
};

function says(text: string) {
  return { type: "assistant", message: { content: text }, session_id: SESSION_ID };
}

/** The turns subscribers saw, each with what Claude said in it and how it ended. */
function turns(events: AgentStreamEvent[]) {
  const seen = new Map<string | undefined, { text: string; end?: string }>();
  for (const event of events) {
    const turnId = "turnId" in event ? event.turnId : undefined;
    const turn = seen.get(turnId) ?? { text: "" };
    if (event.type === "timeline" && event.item.type === "assistant_message") {
      turn.text += event.item.text;
    } else if (/^turn_(completed|failed|canceled)$/.test(event.type)) {
      turn.end = event.type;
    } else if (event.type !== "turn_started") {
      continue;
    }
    seen.set(turnId, turn);
  }
  return seen;
}

function texts(events: AgentStreamEvent[]): string[] {
  return [...turns(events).values()].map((turn) => turn.text);
}

function permissionRequest(events: AgentStreamEvent[]) {
  const event = events.find((candidate) => candidate.type === "permission_requested");
  if (event?.type !== "permission_requested") throw new Error("Claude has not asked yet");
  return event;
}

const open: AgentSession[] = [];

async function connect(claude: FakeClaude) {
  const session = await new ClaudeAgentClient({
    logger: createTestLogger(),
    queryFactory: claude.queryFactory,
    resolveBinary: async () => "/test/claude/bin",
  }).createSession({ provider: "claude", cwd: process.cwd() });
  open.push(session);
  const events: AgentStreamEvent[] = [];
  session.subscribe((event) => events.push(event));
  return { session, events };
}

/** A session whose first prompt, ALPHA, is already answered. */
async function connectAfterAlpha() {
  const claude = new FakeClaude();
  const { session, events } = await connect(claude);
  await session.startTurn("ALPHA");
  await claude.received("ALPHA");
  claude.emit(
    claude.lifecycle("ALPHA", "queued"),
    claude.lifecycle("ALPHA", "started"),
    init,
    success,
    claude.lifecycle("ALPHA", "completed"),
    idle,
  );
  // Usage follows the turn's end, so waiting for it leaves nothing of ALPHA to arrive later.
  await vi.waitFor(() => expect(events.at(-1)?.type).toBe("session_metrics_updated"));
  events.length = 0;
  return { claude, session, events };
}

/** ALPHA is running and Claude has said something in it. */
async function connectDuringAlpha() {
  const claude = new FakeClaude();
  const { session, events } = await connect(claude);
  await session.startTurn("ALPHA");
  await claude.received("ALPHA");
  claude.emit(
    claude.lifecycle("ALPHA", "queued"),
    claude.lifecycle("ALPHA", "started"),
    init,
    says("WORKING"),
  );
  await vi.waitFor(() => expect([...turns(events).values()][0]?.text).toBe("WORKING"));
  return { claude, session, events };
}

afterEach(async () => {
  vi.useRealTimers();
  await Promise.all(open.splice(0).map((session) => session.close()));
});

describe("a send that races Claude waking up on its own", () => {
  test("keeps the wake-up and the prompt in their own turns", async () => {
    const { claude, session, events } = await connectAfterAlpha();

    const { turnId } = await session.startTurn("BETA");
    await claude.received("BETA");
    claude.emit(claude.lifecycle("BETA", "queued"), init, says("WAKE"), success);
    await vi.waitFor(() => expect(texts(events)).toContain("WAKE"));
    claude.emit(
      claude.lifecycle("BETA", "started"),
      init,
      says("ANSWER"),
      success,
      claude.lifecycle("BETA", "completed"),
      idle,
    );

    await vi.waitFor(() => expect(turns(events).get(turnId)?.end).toBe("turn_completed"));
    expect(turns(events).get(turnId)).toEqual({ text: "ANSWER", end: "turn_completed" });
    expect([...turns(events).values()]).toContainEqual({ text: "WAKE", end: "turn_completed" });
  });

  test("lets the wake-up ask for permission while the prompt waits behind it", async () => {
    const { claude, session, events } = await connectAfterAlpha();

    const { turnId } = await session.startTurn("BETA");
    await claude.received("BETA");
    claude.emit(claude.lifecycle("BETA", "queued"), init, says("WAKE"));
    await vi.waitFor(() => expect(texts(events)).toContain("WAKE"));
    const decision = claude.canUseTool!("Bash", { command: "make deploy" }, {
      signal: new AbortController().signal,
      toolUseID: "toolu_deploy",
    } as never);
    const asked = await vi.waitFor(() => permissionRequest(events));
    expect(asked.turnId).not.toBe(turnId);
    await session.respondToPermission(asked.request.id, { behavior: "allow" });
    expect((await decision)?.behavior).toBe("allow");

    claude.emit(success, claude.lifecycle("BETA", "started"), init, says("ANSWER"), success);
    await vi.waitFor(() => expect(turns(events).get(turnId)?.end).toBe("turn_completed"));
    expect(turns(events).get(turnId)?.text).toBe("ANSWER");
  });

  test("gives the prompt's turn everything after Claude reads it mid-wake-up", async () => {
    const { claude, session, events } = await connectAfterAlpha();

    const { turnId } = await session.startTurn("BETA");
    await claude.received("BETA");
    claude.emit(
      claude.lifecycle("BETA", "queued"),
      init,
      says("WAKE"),
      claude.lifecycle("BETA", "started"),
      says("ANSWER"),
      // Claude finishes a prompt it merged into a running turn before that turn's one result.
      claude.lifecycle("BETA", "completed"),
      success,
      idle,
    );

    await vi.waitFor(() => expect(turns(events).get(turnId)?.end).toBe("turn_completed"));
    expect(turns(events).get(turnId)?.text).toBe("ANSWER");
    expect([...turns(events).values()]).toContainEqual({ text: "WAKE", end: "turn_completed" });
  });
});

test("a prompt an older Claude Code merges into a wake-up still ends", async () => {
  const claude = new FakeClaude();
  const { session, events } = await connect(claude);
  await session.startTurn("ALPHA");
  await claude.received("ALPHA");
  claude.emit(init, success, idle, init, says("WAKE"));
  await vi.waitFor(() => expect(texts(events)).toContain("WAKE"));

  const { turnId } = await session.startTurn("BETA");
  await claude.received("BETA");
  claude.emit(says("ANSWER"), success, idle);

  await vi.waitFor(() => expect(turns(events).get(turnId)?.end).toBe("turn_completed"));
  expect(turns(events).get(turnId)?.text).toBe("ANSWER");
});

describe("Stop", () => {
  test("waits until Claude has finished the stopped turn", async () => {
    const { claude, session } = await connectDuringAlpha();

    const order: string[] = [];
    const stopping = session.interrupt().then(() => order.push("stopped"));
    await vi.waitFor(() => expect(claude.interrupt).toHaveBeenCalledTimes(1));
    expect(claude.cancelAsyncMessage).not.toHaveBeenCalled();

    order.push("Claude finished");
    claude.emit({
      ...success,
      subtype: "error_during_execution",
      errors: ["Request was aborted."],
    });
    await stopping;
    expect(order).toEqual(["Claude finished", "stopped"]);
  });

  test("rejects when Claude does not finish in time, and its late output reaches no turn", async () => {
    const { claude, session, events } = await connectDuringAlpha();

    vi.useFakeTimers();
    const outcome = session.interrupt().then(
      () => "resolved",
      () => "rejected",
    );
    await vi.advanceTimersByTimeAsync(3_000);
    expect(await outcome).toBe("rejected");
    vi.useRealTimers();
    events.length = 0;

    const { turnId } = await session.startTurn("BETA");
    await claude.received("BETA");
    claude.emit(
      claude.lifecycle("BETA", "queued"),
      says("LATE"),
      success,
      claude.lifecycle("ALPHA", "cancelled"),
      claude.lifecycle("BETA", "started"),
      init,
      says("ANSWER"),
      success,
    );

    await vi.waitFor(() => expect(turns(events).get(turnId)?.end).toBe("turn_completed"));
    expect([...turns(events)]).toEqual([[turnId, { text: "ANSWER", end: "turn_completed" }]]);
  });

  test("swallows a stopped prompt that Claude only announces afterwards", async () => {
    const claude = new FakeClaude();
    const { session, events } = await connect(claude);
    const alpha = await session.startTurn("ALPHA");
    await claude.received("ALPHA");
    claude.emit(claude.lifecycle("ALPHA", "queued"), claude.lifecycle("ALPHA", "started"));
    const stopping = session.interrupt();
    claude.emit(init, stoppedBeforePromptCheck, claude.lifecycle("ALPHA", "cancelled"));
    await stopping;

    const beta = await session.startTurn("BETA");
    await claude.received("BETA");
    claude.emit(
      claude.lifecycle("BETA", "queued"),
      claude.lifecycle("BETA", "started"),
      init,
      says("ANSWER"),
      success,
    );

    await vi.waitFor(() => expect(turns(events).get(beta.turnId)?.end).toBe("turn_completed"));
    expect([...turns(events)]).toEqual([
      [alpha.turnId, { text: "", end: "turn_canceled" }],
      [beta.turnId, { text: "ANSWER", end: "turn_completed" }],
    ]);
  });

  test("settles on idle when an older Claude Code reports nothing else for the prompt", async () => {
    const claude = new FakeClaude();
    const { session, events } = await connect(claude);
    await session.startTurn("ALPHA");
    await claude.received("ALPHA");
    const stopping = session.interrupt();
    await vi.waitFor(() => expect(claude.interrupt).toHaveBeenCalledTimes(1));
    claude.emit(idle);
    await stopping;

    const { turnId } = await session.startTurn("BETA");
    await claude.received("BETA");
    claude.emit(init, says("ANSWER"), success, idle);
    await vi.waitFor(() => expect(turns(events).get(turnId)?.end).toBe("turn_completed"));
    expect(turns(events).get(turnId)?.text).toBe("ANSWER");
  });
});

describe("a send while Claude is starting", () => {
  test("is accepted once Claude can take it", async () => {
    const claude = new FakeClaude({ slowBoot: true });
    const { session } = await connect(claude);

    const order: string[] = [];
    const starting = session.startTurn("ALPHA").then(() => order.push("accepted"));
    await vi.waitFor(() => expect(claude.canUseTool).toBeDefined());
    expect(claude.prompts).toEqual([]);

    order.push("booted");
    claude.finishBoot();
    await starting;
    expect(order).toEqual(["booted", "accepted"]);
    await claude.received("ALPHA");
  });

  test("is refused, not dropped, when it is stopped first", async () => {
    const claude = new FakeClaude({ slowBoot: true });
    const { session, events } = await connect(claude);

    const starting = session.startTurn("ALPHA");
    await vi.waitFor(() => expect(claude.canUseTool).toBeDefined());
    await session.interrupt();

    await expect(starting).rejects.toBeInstanceOf(AgentTurnStartCanceledError);
    expect(events.at(-1)?.type).toBe("turn_canceled");

    claude.finishBoot();
    await session.startTurn("BETA");
    await claude.received("BETA");
    expect(claude.prompts.map((prompt) => prompt.text)).toEqual(["BETA"]);
  });
});

test("a queued prompt Claude cancels ends its turn", async () => {
  const { claude, session, events } = await connectAfterAlpha();

  const { turnId } = await session.startTurn("BETA");
  await claude.received("BETA");
  claude.emit(claude.lifecycle("BETA", "queued"), claude.lifecycle("BETA", "cancelled"));

  await vi.waitFor(() => expect(turns(events).get(turnId)?.end).toBe("turn_canceled"));
});
