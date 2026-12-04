<script lang="ts">
	import { enhance } from '$app/forms';

	let { form } = $props();
	let busy = $state(false);
</script>

<svelte:head><title>Plain English</title></svelte:head>

<main>
	<h1>Plain English</h1>
	<p>
		A starter app from the Charity Tools Hack Day. Paste some service information and get a plainer
		version.
	</p>

	<form
		method="POST"
		use:enhance={() => {
			busy = true;
			return async ({ update }) => {
				await update({ reset: false });
				busy = false;
			};
		}}
	>
		<label for="text">Text</label>
		<textarea id="text" name="text" rows="8">{form?.text ?? ''}</textarea>
		<button disabled={busy}>{busy ? 'Thinking…' : 'Make it plainer'}</button>
	</form>

	{#if form?.error}<p class="error" role="alert">{form.error}</p>{/if}
	{#if form?.answer}
		<h2>Plainer</h2>
		<div class="answer">{form.answer}</div>
	{/if}
</main>

<style>
	:global(body) {
		font-family: system-ui, sans-serif;
		line-height: 1.55;
		margin: 0;
	}
	main {
		max-width: 42rem;
		margin: 0 auto;
		padding: 2rem 1rem;
	}
	label {
		display: block;
		font-weight: 600;
		margin-bottom: 0.25rem;
	}
	textarea {
		width: 100%;
		box-sizing: border-box;
		font: inherit;
		padding: 0.5rem;
	}
	button {
		margin-top: 0.75rem;
		font: inherit;
		padding: 0.5rem 1rem;
	}
	.answer {
		white-space: pre-wrap;
		padding: 1rem;
		border: 1px solid #ccc;
		border-radius: 0.4rem;
	}
	.error {
		color: #b42318;
	}
</style>
