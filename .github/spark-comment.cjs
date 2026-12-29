const marker = '<!-- pleasant-spark-benchmarks -->'
const units = { ps: 1e-9, ns: 1e-6, 'µs': 1e-3, us: 1e-3, ms: 1, s: 1000 }

// Criterion prints the point estimate between the two confidence bounds.
// Short benchmark names share a line with the timing, longer ones precede it.
function table(log) {
  const rows = new Map()
  let target, phase, previous
  for (const line of log.split(/\r?\n/)) {
    const header = line.match(/^(PR base:|PR candidate:|Running) benches\/(\S+)/)
    if (header) {
      target = header[2]
      phase = header[1] === 'PR base:' ? 'before' : 'after'
      continue
    }
    if (!target || !line.trim()) continue
    const timing = line.match(/time:\s+\[[\d.]+ \S+ ([\d.]+) (\S+) [\d.]+ \S+\]/)
    if (timing) {
      const name = line.slice(0, timing.index).trim() || previous
      const ms = Number(timing[1]) * units[timing[2]]
      if (!name || !Number.isFinite(ms) || ms <= 0) continue
      const key = target + '/' + name
      if (!rows.has(key)) rows.set(key, {})
      rows.get(key)[phase] = ms
    }
    previous = line.trim()
  }

  const output = [
    '| Benchmark | Before (ms) | After (ms) | Change |',
    '| --- | ---: | ---: | ---: |',
  ]
  for (const [key, {before, after}] of rows) {
    if (!after) continue
    // Treat check output as untrusted text, including names supplied by a PR.
    const name = key.replace(/[^a-zA-Z0-9_ .:/()+-]/g, '_').slice(0, 160)
    const delta = before ? (after / before - 1) * 100 : null
    const change = before ? (delta > 0 ? '+' : '') + delta.toFixed(1) + '%' : 'New'
    output.push(['', '`' + name + '`', before?.toFixed(4) ?? '—', after.toFixed(4), change, ''].join(' | ').trim())
  }
  return output.length > 2 ? output.join('\n') : null
}

module.exports = async ({github, context, core}) => {
  const repo = context.repo
  const run = context.payload.workflow_run
  // Only perf runs checked out a baseline. The label may have changed since then.
  const {data: {jobs}} = await github.rest.actions.listJobsForWorkflowRunAttempt({
    ...repo, run_id: run.id, attempt_number: run.run_attempt,
  })
  const compared = jobs.some(job => job.steps?.some(step =>
    step.name === 'Check out the PR base for benchmark comparisons' && step.conclusion === 'success'))
  if (!compared) return

  const sha = run.head_sha
  const id = 'pleasant-spark ' + run.id + '.' + run.run_attempt
  // Spark starts after artifact upload, independently of the Actions job.
  let check
  for (let i = 0; i < 60; i++) {
    const {data} = await github.rest.checks.listForRef({
      ...repo, ref: sha, check_name: `Spark GPU: ${run.display_title}`, filter: 'all', per_page: 100,
    })
    check = data.check_runs.find(c => c.app?.slug === 'recurse-llm-gpu-jobs' &&
      c.status === 'completed' && c.output.text?.split(/\r?\n/).includes(id))
    if (check) break
    await new Promise(resolve => setTimeout(resolve, 15000))
  }
  if (!check) return core.warning('No matching Spark output within 15 minutes.')
  if (check.conclusion !== 'success') return core.warning('Spark failed. Skipping incomplete timings.')
  const results = table(check.output.text)
  if (!results) return core.warning('No Criterion timings in the Spark check.')

  // Fork workflows can have an empty pull_requests array.
  const prs = run.pull_requests.length ? run.pull_requests :
    (await github.rest.repos.listPullRequestsAssociatedWithCommit({...repo, commit_sha: sha})).data
  const matches = prs.filter(pr => pr.head.sha === sha && pr.base.repo.id === context.payload.repository.id)
  if (matches.length !== 1) return core.warning('No unique PR for this commit.')
  const number = matches[0].number
  const {data: pr} = await github.rest.pulls.get({...repo, pull_number: number})
  if (pr.state !== 'open' || pr.head.sha !== sha ||
      !pr.labels.some(label => label.name.toLowerCase() === 'perf')) return

  const body = [
    marker,
    '### NVIDIA GB10 benchmarks',
    'Base vs. PR at `' + sha.slice(0, 7) + '`.',
    results,
    'Changes compare point estimates. [Spark log and statistical analysis](' + check.html_url + ')',
  ].join('\n\n')
  const comments = await github.paginate(github.rest.issues.listComments, {...repo, issue_number: number, per_page: 100})
  const existing = comments.find(c => c.user.login === 'github-actions[bot]' && c.body.startsWith(marker))
  if (existing) {
    await github.rest.issues.updateComment({...repo, comment_id: existing.id, body})
  } else {
    await github.rest.issues.createComment({...repo, issue_number: number, body})
  }
}
