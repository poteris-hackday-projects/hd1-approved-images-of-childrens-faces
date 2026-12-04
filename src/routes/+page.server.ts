import { fail } from '@sveltejs/kit';
import { complete } from '#lib/server/llm.js';

// An example to replace: rewrite text in plain English. Change the system prompt, add
// fields, or throw it away and build what your charity partner needs.
const SYSTEM = `You help small UK charities. Rewrite the user's text in plain English
for the people the charity supports: short sentences, everyday words, no jargon.
Keep every fact. Do not add anything.`;

export const actions = {
	default: async ({ request }) => {
		const text = String((await request.formData()).get('text') ?? '').trim();
		if (!text) return fail(400, { text, error: 'Paste some text first' });
		if (text.length > 8000) return fail(400, { text, error: 'That is too long for this demo' });
		try {
			const answer = await complete([
				{ role: 'system', content: SYSTEM },
				{ role: 'user', content: text }
			]);
			return { text, answer };
		} catch (e) {
			console.error(e);
			return fail(502, { text, error: (e as Error).message });
		}
	}
};
