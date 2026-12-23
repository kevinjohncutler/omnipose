-- Pandoc's gfm writer flattens definition lists; keep them as <dl>, styled like the command-line reference.
function DefinitionList(el)
  local out = pandoc.List({ pandoc.RawBlock('html', '<dl class="cli-args">') })
  for _, item in ipairs(el.content) do
    out:insert(pandoc.RawBlock('html', '<dt>'))
    out:insert(pandoc.Para(item[1]))
    out:insert(pandoc.RawBlock('html', '</dt>'))
    for _, def in ipairs(item[2]) do
      out:insert(pandoc.RawBlock('html', '<dd>'))
      out:extend(def)
      out:insert(pandoc.RawBlock('html', '</dd>'))
    end
  end
  out:insert(pandoc.RawBlock('html', '</dl>'))
  return out
end
