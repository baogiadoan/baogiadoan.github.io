# frozen_string_literal: true

# Fold this site's own Sass into the main.css cache-bust digest.
#
# jekyll-cache-bust versions main.css by hashing the directory "assets/_sass",
# a path this site does not have: its partials live in "_sass" and its entry
# point is "assets/css/main.scss". al_folio_core patches the lookup to fall
# back to the *gem's* partials, so the digest tracked only gem styles. Editing
# _sass/_custom.scss therefore left "?v=" byte-identical, and browsers paired
# newly built HTML with a stale stylesheet until the 10-minute GitHub Pages
# max-age lapsed.
#
# Appending the site's Sass to whatever the gem resolves keeps both tracked:
# a gem upgrade and a local style edit each change the hash.
module SiteSassCacheBust
  ROOT = File.expand_path("..", __dir__)
  SOURCES = ["_sass/**/*", "assets/css/*.scss"].freeze

  private

  def directory_files_content
    # Hashing is over bytes, so splice in binary to stay encoding-agnostic:
    # the partials are UTF-8 while Ruby's default external encoding is
    # US-ASCII whenever the build shell has no LANG set.
    super.to_s.b + local_sass_content
  end

  def local_sass_content
    SOURCES.flat_map { |pattern| Dir[File.join(ROOT, pattern)].sort }
           .reject { |path| File.directory?(path) }
           .map { |path| File.binread(path) }
           .join
  end
end

# Jekyll requires _plugins before the gems named in _config.yml, so prepending
# here at load time would put al_folio_core's own patch -- which overrides
# directory_files_content without calling super -- in front of this one and
# silently skip it. :site, :after_init runs once every plugin is loaded.
Jekyll::Hooks.register :site, :after_init do
  digester = Jekyll::CacheBust::CacheDigester
  digester.prepend(SiteSassCacheBust) unless digester.ancestors.include?(SiteSassCacheBust)
end
