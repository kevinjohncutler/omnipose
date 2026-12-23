import { defineCollection, z } from 'astro:content';
import { docsLoader } from '@astrojs/starlight/loaders';
import { docsSchema } from '@astrojs/starlight/schema';

export const collections = {
	docs: defineCollection({
		loader: docsLoader(),
		// `sinebow: N` colors the page title, like the :sinebowN: title roles in the Sphinx site
		schema: docsSchema({ extend: z.object({ sinebow: z.number().optional(), hideTitle: z.boolean().optional() }) }),
	}),
};
