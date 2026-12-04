/**
 * Environment variables the app reads (SvelteKit 3), when it runs (none is `static`, so
 * none is read at build time). Server code imports them from `$app/env/private`.
 *
 * - Plain settings (not secret) for the live app are in wrangler.jsonc ("vars"): change
 *   them with a commit.
 * - Secrets are on your project's page in the hack day app (Environment): it puts them on
 *   the live app's Worker, where they work straight away with no deploy. The build never
 *   has them, so keep them non-static.
 * - On your laptop they come from .env.development (committed, laptop-safe values), then
 *   .env.development.local (git-ignored: your secrets, copied from the project page), which
 *   wins in both `pnpm dev` and `pnpm preview`.
 */
import { defineEnvVars } from '@sveltejs/kit/env';

const optional = (description: string) => ({
	description,
	schema: (value: string | undefined) => value || undefined
});

export const variables = defineEnvVars({
	OPENROUTER_API_KEY: optional(
		"Your project's LLM key: a secret on your project's page in the hack day app."
	),
	OPENROUTER_MODEL: {
		description: "Model to use, from openrouter.ai/models. Default 'openrouter/auto'.",
		schema: (value: string | undefined) => value || 'openrouter/auto'
	},
	SITE_URL: optional(
		"The app's own address, e.g. for links in emails. Locally http://localhost:8787."
	),
	SMTP_URL: optional(
		'Where to send email over SMTP, if your app does. Locally Mailpit, smtp://localhost:1025.'
	)
});
