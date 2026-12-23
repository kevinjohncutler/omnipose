// @ts-check
import fs from 'node:fs';
import { createRequire } from 'node:module';
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { ExpressiveCodeTheme } from '@astrojs/starlight/expressive-code';
import { pluginLineNumbers } from '@expressive-code/plugin-line-numbers';
import starlightPydocs, { pydocsSidebarGroup } from 'starlight-pydocs';
import starlightLinksValidator from 'starlight-links-validator';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import apiInclude from './pydocs-include.json' with { type: 'json' };
import sidebarGroups from './sidebar.json' with { type: 'json' };

const OMNI_SRC = process.env.OMNI_SRC;
// build.sh runs a first pass before the content exists, only to produce dist/api/omnipose/symbols.json
const FIRST_PASS = process.env.OMNI_FIRST_PASS === '1';
// the KaTeX stylesheet of the version rehype-katex renders with; class names differ between versions
const katexCss = createRequire(createRequire(import.meta.url).resolve('rehype-katex')).resolve('katex/dist/katex.min.css');
const theme = (m) => ExpressiveCodeTheme.fromJSONString(fs.readFileSync(`./src/themes/omnipose-${m}.json`, 'utf8'));

// search results: leave the kind badges and the # links out of the API headings
const searchTitles = { name: 'search-titles', hooks: { 'astro:build:done': ({ dir }) => {
	const api = new URL('api/', dir);
	for (const f of fs.readdirSync(api, { recursive: true }).filter((f) => f.endsWith('.html'))) {
		const page = new URL(f, api);
		fs.writeFileSync(page, fs.readFileSync(page, 'utf8').replace(/(<(?:a|span)\s+)(class="pyd-(?:anchor|badge)[ "])/g, '$1data-pagefind-ignore $2'));
	}
} } };

export default defineConfig({
	markdown: {
		remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex],
		// API signatures (starlight-pydocs) use the same Pygments-derived colors as code blocks
		shikiConfig: { themes: { light: JSON.parse(fs.readFileSync('./src/themes/omnipose-light.json', 'utf8')), dark: JSON.parse(fs.readFileSync('./src/themes/omnipose-dark.json', 'utf8')) } },
	},
	integrations: [
		searchTitles,  // before starlight, which builds the search index
		starlight({
			title: 'Omnipose',
			logo: { src: './src/assets/logo.png', replacesTitle: true },
			favicon: '/icon.ico',
			customCss: [katexCss, './src/styles/omnipose.css', './src/styles/sidebar-colors.css', './src/styles/furo-layout.css'],
			head: [{ tag: 'script', attrs: { src: '/omnipose.js', defer: true } }],
			components: {
				PageTitle: './src/components/PageTitle.astro',
				Header: './src/components/Header.astro',
				ThemeSelect: './src/components/ThemeToggle.astro',
			},
			expressiveCode: {
				themes: [theme('dark'), theme('light')],
				plugins: [pluginLineNumbers()],
				defaultProps: { showLineNumbers: false, overridesByLang: { 'bash,sh': { frame: 'code' } } },  // no terminal title bar
				// Furo code: 13 px SF Mono stack at 1.5 line height, 10 / 14 px padding, no frame
				styleOverrides: {
					codeFontFamily: 'SFMono-Regular, Menlo, Consolas, Monaco, "Liberation Mono", "Lucida Console", monospace',
					codeFontSize: '0.8125rem', codeLineHeight: '1.5', codePaddingBlock: '0.625rem', codePaddingInline: '0.875rem',
					borderRadius: '3px', borderWidth: '0px', frames: { frameBoxShadowCssValue: 'none' },
				},
			},
			plugins: [
				starlightPydocs({
					packages: [{
						name: 'omnipose', search: [OMNI_SRC], docstringStyle: 'numpy', extensions: ['../tools/griffe_omnipose.py'],
						members: { include: apiInclude },
						sourceLink: { host: 'github', repo: 'kevinjohncutler/omnipose', ref: 'main', root: '../..' },
						sidebar: { label: 'API', collapsed: true },
					}],
				}),
				starlightLinksValidator({ errorOnInvalidHashes: true, exclude: ['/api/**'] }),
			],
			sidebar: FIRST_PASS ? [{ label: 'API', items: [{ ...pydocsSidebarGroup }] }] : [
				sidebarGroups[0],
				{
					label: 'Examples',
					items: [
						{ label: 'In a notebook', collapsed: true, items: [
							{ label: 'Overview', link: '/notebook/' },
							'examples/mono_channel_bact', 'examples/multi_channel_cyto', 'examples/mono_channel_3d',
						] },
						'command',
					],
				},
				{ label: 'Project', items: [{ ...pydocsSidebarGroup }, 'cli'] },
				sidebarGroups[3],
			],
		}),
	],
});
