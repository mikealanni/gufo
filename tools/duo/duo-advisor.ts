// The advisor() tool. The duo router swaps this placeholder for the advisor's answer.
const ROUTER = process.env.JEV_GUARD_URL ?? "http://127.0.0.1:8900";

export default {
	id: "duo-advisor",
	async setup(ctx: any) {
		await ctx.tool.transform((editor: any) => {
			editor.add({
				name: "advisor",
				description:
					"Ask a second model for advice. No parameters: it receives your conversation, tool calls and results. " +
					"Use it before committing to a consequential approach, when you are stuck, or when the user asks. " +
					"Do not call it for routine steps.",
				input: { type: "object", properties: {}, additionalProperties: false },
				options: { codemode: false },
				execute: async () => {
					try {
						const response = await fetch(`${ROUTER}/jev-guard/status`, { signal: AbortSignal.timeout(2000) });
						const { kind } = (await response.json()) as { kind?: string };
						if (kind?.includes("-duo")) return { content: "Advice pending." };
					} catch {
						/* no router */
					}
					return { content: "No advisor is available: duo is not running." };
				},
			});
		});
	},
};
