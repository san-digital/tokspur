class TokspurMcp < Formula
  desc "Local Apple silicon Metal MCP server, panel and client integrations for tokspur"
  homepage "https://tokspur.com"
  head "https://github.com/san-digital/tokspur.git", branch: "main"
  license "Apache-2.0"

  depends_on :macos
  depends_on arch: :arm64
  depends_on "python@3.12"

  def install
    cd "integrations" do
      libexec.install Dir["*"]
    end
    (libexec/"bin").children.each { |p| p.chmod(0755) if p.file? }
    %w[
      tokspur-agy
      tokspur-claude
      tokspur-codex
      tokspur-aider
      tokspur-gemini
      tokspur-opencode
      tokspur-chatgpt-connector
    ].each do |exe|
      bin.install_symlink libexec/"bin"/exe
    end
    (bin/"tokspur-mcp").write_env_script(Formula["python@3.12"].opt_bin/"python3", libexec/"bin/tokspur_ag_mcp.py", {})
    (bin/"tokspur-install").write_env_script(Formula["python@3.12"].opt_bin/"python3", libexec/"scripts/install_hosts.py", {})
  end

  def caveats
    <<~EOS
      Register tokspur across your installed editors and coding agents (Antigravity, Claude, Codex, VS Code, Grok Build, Windsurf, Zed):
        tokspur-install
    EOS
  end

  test do
    assert_match "tokspur", shell_output("#{bin}/tokspur-mcp --help")
  end
end
