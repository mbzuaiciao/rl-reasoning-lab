import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeSlug from 'rehype-slug';
import rehypeShiki from '@shikijs/rehype';
import rehypeStringify from 'rehype-stringify';
import { visit } from 'unist-util-visit';
import { DOCS_METADATA } from './data';
import type { ProcessedMarkdown, TableOfContentsItem } from './types';

// Slug generator matching standard GitHub/rehype-slug convention
export function slugify(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, '')
    .trim()
    .replace(/\s+/g, '-');
}

const INDEXED_DOC_SLUGS = new Set(DOCS_METADATA.map(d => d.slug));
const GITHUB_BLOB_BASE = 'https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main';

// Rewrite relative repo markdown links to web routes
function rewriteLinkHref(href: string): string {
  if (!href) return href;
  if (href.startsWith('http://') || href.startsWith('https://') || href.startsWith('#') || href.startsWith('mailto:')) {
    return href;
  }
  const [base, anchor] = href.split('#');
  const hash = anchor ? `#${anchor}` : '';

  // Match companion learning guide files
  const guideMatch = base.match(/(?:tutorials\/guides\/|\.\/)?(0[3-6]_[a-zA-Z0-9_]+_learning_guide)\.md$/);
  if (guideMatch) {
    return `/guides/${guideMatch[1]}${hash}`;
  }

  // Match tutorial files
  const tutMatch = base.match(/(?:tutorials\/)?(0[1-9]_[a-zA-Z0-9_]+)\.md$/);
  if (tutMatch) {
    return `/tutorials/${tutMatch[1]}${hash}`;
  }

  // Match docs files that have web pages; link unindexed repo docs to GitHub
  const docMatch = base.match(/(?:docs\/)?([a-zA-Z0-9_]+)\.md$/);
  if (docMatch) {
    if (INDEXED_DOC_SLUGS.has(docMatch[1])) {
      return `/docs/${docMatch[1]}${hash}`;
    }
    const cleanDoc = base.replace(/^(\.\.\/)+/, '');
    const docPath = cleanDoc.startsWith('docs/') ? cleanDoc : `docs/${cleanDoc}`;
    return `${GITHUB_BLOB_BASE}/${docPath}${hash}`;
  }

  // Match committed results json files
  if (base.includes('results/') && base.endsWith('.json')) {
    return `/results${hash}`;
  }

  // Link source, test, and experiment files directly to GitHub blob view
  const repoFileMatch = base.match(/^(?:\.\.\/)+((?:src|tests|experiments)\/.+)$/);
  if (repoFileMatch) {
    return `${GITHUB_BLOB_BASE}/${repoFileMatch[1]}${hash}`;
  }

  return href;
}

// Remark plugin to rewrite links and extract document title & TOC
function remarkStructurePlugin(meta: { toc: TableOfContentsItem[]; title: string }) {
  return (tree: any) => {
    visit(tree, 'heading', (node: any) => {
      // Extract text content from heading
      const textParts: string[] = [];
      visit(node, 'text', (t: any) => {
        textParts.push(t.value);
      });
      visit(node, 'inlineCode', (c: any) => {
        textParts.push(c.value);
      });
      const headingText = textParts.join('').trim();

      if (node.depth === 1 && !meta.title) {
        meta.title = headingText;
      }

      if (node.depth >= 2 && node.depth <= 3) {
        meta.toc.push({
          id: slugify(headingText),
          text: headingText,
          depth: node.depth
        });
      }
    });

    visit(tree, 'link', (node: any) => {
      if (node.url) {
        node.url = rewriteLinkHref(node.url);
      }
    });
  };
}

// Custom rehype plugin to add external link security attributes
function rehypeExternalLinksPlugin() {
  return (tree: any) => {
    visit(tree, 'element', (node: any) => {
      if (node.tagName === 'a' && node.properties?.href) {
        const href = String(node.properties.href);
        if (href.startsWith('http://') || href.startsWith('https://')) {
          node.properties.target = '_blank';
          node.properties.rel = 'noopener noreferrer';
        }
      }
    });
  };
}

// Custom rehype plugin to wrap tables in responsive scroll container
function rehypeTableWrapPlugin() {
  return (tree: any) => {
    visit(tree, 'element', (node: any, index: any, parent: any) => {
      if (
        node.tagName === 'table' &&
        parent &&
        (!parent.properties?.className || !parent.properties.className.includes('table-wrapper'))
      ) {
        const wrapper = {
          type: 'element',
          tagName: 'div',
          properties: { className: ['table-wrapper'] },
          children: [node]
        };
        parent.children[index] = wrapper;
      }
    });
  };
}

export async function processMarkdown(raw: string): Promise<ProcessedMarkdown> {
  const meta = { toc: [] as TableOfContentsItem[], title: '' };

  const processor = unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkMath)
    .use(remarkStructurePlugin, meta)
    .use(remarkRehype, { allowDangerousHtml: true })
    .use(rehypeKatex)
    .use(rehypeSlug)
    .use(rehypeTableWrapPlugin)
    .use(rehypeExternalLinksPlugin)
    .use(rehypeShiki, {
      themes: {
        light: 'github-light',
        dark: 'github-dark'
      }
    })
    .use(rehypeStringify, { allowDangerousHtml: true });

  const result = await processor.process(raw);
  const html = String(result);

  return {
    html,
    toc: meta.toc,
    title: meta.title || 'RL Reasoning Lab',
    raw
  };
}
