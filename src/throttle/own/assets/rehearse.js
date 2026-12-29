/* Throttle rehearse: the rule language and plain-English patterns, in JavaScript.
 * A line-for-line port of throttle/own/rehearse_rules.py for the "try a rule" box.
 * tests/fixtures/rehearse_rules.json runs the same cases through both. No network, no eval. */
(function (root) {
  'use strict';
  var FIELDS = ['tool', 'amount', 'agent', 'customer', 'currency', 'outcome', 'request'];
  var ORDER_OPS = ['>', '>=', '<', '<='];
  var EFFECTS = ['block', 'human', 'allow'];
  var KEYS = ['customer', 'agent'];
  var PERIODS = ['day', 'hour'];
  var KEYWORDS = ['any', 'where', 'and', 'per', 'contains', 'in', 'block', 'human', 'allow'];
  var MAX_RULE = 500;
  var EXAMPLE = 'refund_order where amount > 200 -> human';
  var TOKEN = /\s*(?:(->|\u2192|=>)|(>=|<=|==|!=|>|<|=)|("(?:[^"\\]|\\.)*"|'[^']*')|(\$\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?-?\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*(?:[.\-][A-Za-z0-9_]+)*)|([\[\],]))/y;
  var KINDS = ['arrow', 'op', 'str', 'num', 'word', 'punct'];
  var SIMPLE = /^[A-Za-z_][A-Za-z0-9_]*(?:[.\-][A-Za-z0-9_]+)*$/;
  var ARG = /^(?:arguments|args)\.([A-Za-z_][A-Za-z0-9_]*)$/;
  var NUMBER = /^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$/;
  var RULE_LANGUAGE = /->|\u2192|=>|[<>\[]|==|!=/;

  function RuleError(message) { this.name = 'RuleError'; this.message = message; }
  RuleError.prototype = Object.create(Error.prototype);
  function fail(message) { throw new RuleError(message); }
  function has(list, x) { return list.indexOf(x) !== -1; }

  // --- The rule language ----------------------------------------------------

  function tokens(text) {
    var out = [], pos = 0;
    while (text.slice(pos).trim()) {
      TOKEN.lastIndex = pos;
      var m = TOKEN.exec(text);
      if (!m) fail('unexpected "' + text.slice(pos).trim().charAt(0) + '". Write rules like: ' + EXAMPLE);
      for (var k = 1; k <= 6; k++) if (m[k] !== undefined) { out.push([KINDS[k - 1], m[k]]); break; }
      pos = TOKEN.lastIndex;
    }
    return out;
  }

  function fmtNumber(v) { return String(v); }
  function number(text) { return parseFloat(text.replace(/[$,]/g, '')); }
  function string(text) {
    if (text.charAt(0) === '"') {
      try { return String(JSON.parse(text)); } catch (e) { fail('a quoted value has a bad escape'); }
    }
    return text.slice(1, -1);
  }

  function Reader(text) { this.toks = tokens(text); this.i = 0; }
  Reader.prototype.peek = function () { return this.i < this.toks.length ? this.toks[this.i] : null; };
  Reader.prototype.take = function () { var t = this.peek(); if (t) this.i++; return t; };
  Reader.prototype.word = function (choices) {
    var t = this.peek();
    if (t && t[0] === 'word' && has(choices, t[1].toLowerCase())) { this.i++; return t[1].toLowerCase(); }
    return null;
  };
  function isTok(t, kind, text) { return !!t && t[0] === kind && t[1] === text; }

  function value(tok, after) {
    if (!tok) fail('expected a value after "' + after + '"');
    if (tok[0] === 'num') return number(tok[1]);
    if (tok[0] === 'str') return string(tok[1]);
    if (tok[0] === 'word' && !has(KEYWORDS, tok[1].toLowerCase())) return tok[1];
    fail('expected a value after "' + after + '", not "' + tok[1] + '"');
  }

  function condition(r) {
    var tok = r.take();
    if (!tok || tok[0] !== 'word') fail('expected a field after where: ' + FIELDS.join(', ') + ' or arguments.NAME');
    var name = tok[1], arg = ARG.exec(name);
    var field = arg ? 'arguments.' + arg[1] : name.toLowerCase();
    if (!arg && !has(FIELDS, field)) fail('unknown field "' + name + '". Use ' + FIELDS.join(', ') + ' or arguments.NAME');
    tok = r.take();
    var op = null;
    if (tok && tok[0] === 'op') op = tok[1] === '=' ? '==' : tok[1];
    else if (tok && tok[0] === 'word' && has(['contains', 'in'], tok[1].toLowerCase())) op = tok[1].toLowerCase();
    if (op === null) fail('expected an operator after "' + name + '": > >= < <= == != contains in');
    var val;
    if (op === 'in') {
      if (!isTok(r.take(), 'punct', '[')) fail('"in" needs a list, like tool in [delete_account, close_account]');
      val = [];
      for (;;) {
        val.push(value(r.take(), '['));
        var nxt = r.take();
        if (isTok(nxt, 'punct', ']')) break;
        if (!isTok(nxt, 'punct', ',')) fail('a list needs commas between values and a closing "]"');
      }
    } else {
      val = value(r.take(), op);
    }
    var items = Array.isArray(val) ? val : [val];
    if (field === 'amount' && (op === 'contains' || items.some(function (v) { return typeof v === 'string'; })))
      fail('amount compares with a number, like amount > 200');
    if (has(ORDER_OPS, op) && typeof val !== 'number') fail(op + ' needs a number, like amount ' + op + ' 200');
    if (has(ORDER_OPS, op) && !(field === 'amount' || arg)) fail('use ' + op + ' with amount or an argument, not ' + field);
    return { field: field, op: op, value: val };
  }

  function parseRule(text) {
    if (text.length > MAX_RULE) fail('a rule can be at most ' + MAX_RULE + ' characters');
    var r = new Reader(text);
    var tok = r.take();
    if (!tok) fail('the rule is empty. Write rules like: ' + EXAMPLE);
    var low = tok[0] === 'word' ? tok[1].toLowerCase() : null;
    if (low === null || (low !== 'any' && has(KEYWORDS, low))) fail('start with a tool name or any. Write rules like: ' + EXAMPLE);
    var target = low === 'any' ? 'any' : tok[1];
    var where = [];
    if (r.word(['where'])) {
      where.push(condition(r));
      while (r.word(['and'])) where.push(condition(r));
    }
    var rate = null;
    if (r.word(['per'])) {
      var key = r.word(KEYS), again = r.word(['per']), period = r.word(PERIODS), op = r.take(), limit = r.take();
      if (key === null || again === null || period === null || !op || !has(['>', '>='], op[1])
          || !limit || limit[0] !== 'num' || !/^\d+$/.test(limit[1]))
        fail('write a rate as: per customer per day > 3 (or per agent per hour >= 10)');
      rate = { key: key, period: period, op: op[1], limit: parseInt(limit[1], 10) };
    }
    tok = r.take();
    if (!tok || tok[0] !== 'arrow')
      fail('expected "-> block", "-> human" or "-> allow" at the end' + (tok ? ', not "' + tok[1] + '"' : ''));
    var effect = r.word(EFFECTS);
    if (effect === null) fail('the effect must be block, human or allow');
    var extra = r.peek();
    if (extra) fail('unexpected "' + extra[1] + '" after the effect');
    return { target: target, where: where, rate: rate, effect: effect };
  }

  function show(v, field) {
    if (Array.isArray(v)) return '[' + v.map(function (x) { return show(x, field); }).join(', ') + ']';
    if (typeof v === 'number') return fmtNumber(v);
    var quote = field === 'request' || field.indexOf('arguments.') === 0 || !SIMPLE.test(v) || has(KEYWORDS, v.toLowerCase());
    return quote ? JSON.stringify(v) : v;
  }

  function canonical(rule) {
    var text = rule.target;
    if (rule.where.length)
      text += ' where ' + rule.where.map(function (c) { return c.field + ' ' + c.op + ' ' + show(c.value, c.field); }).join(' and ');
    if (rule.rate) text += ' per ' + rule.rate.key + ' per ' + rule.rate.period + ' ' + rule.rate.op + ' ' + rule.rate.limit;
    return text + ' -> ' + rule.effect;
  }

  // --- Matching -------------------------------------------------------------

  function asNumber(v) {
    if (typeof v === 'boolean') return null;
    if (typeof v === 'number') return v;
    if (typeof v === 'string' && v.length <= 40 && NUMBER.test(v.trim())) return parseFloat(v.trim());
    return null;
  }
  function asText(v) {
    if (typeof v === 'string') return v;
    if (typeof v === 'boolean') return v ? 'true' : 'false';
    if (typeof v === 'number') return fmtNumber(v);
    return JSON.stringify(v);
  }
  function fieldOf(a, field) {
    if (field.indexOf('arguments.') === 0) { var args = a.arguments || {}; var k = field.slice(10); return Object.prototype.hasOwnProperty.call(args, k) ? args[k] : null; }
    return a[field] === undefined ? null : a[field];
  }
  function equal(left, right) {
    if (typeof right === 'number') { var n = asNumber(left); return n !== null && n === right; }
    return asText(left).toLowerCase() === right.toLowerCase();
  }
  function holds(c, a) {
    var left = fieldOf(a, c.field);
    if (left === null) return false;
    var op = c.op, right = c.value;
    if (has(ORDER_OPS, op)) {
      var n = asNumber(left);
      if (n === null) return false;
      return op === '>' ? n > right : op === '>=' ? n >= right : op === '<' ? n < right : n <= right;
    }
    if (op === '==') return equal(left, right);
    if (op === '!=') return !equal(left, right);
    if (op === 'contains') return asText(left).toLowerCase().indexOf((typeof right === 'number' ? fmtNumber(right) : right).toLowerCase()) !== -1;
    return right.some(function (item) { return equal(left, item); });
  }

  function matches(rule, actions) {
    var target = rule.target.toLowerCase();
    var base = actions.map(function (a) {
      return (target === 'any' || String(a.tool || '').toLowerCase() === target)
        && rule.where.every(function (c) { return holds(c, a); });
    });
    var rate = rule.rate;
    if (!rate) return base;
    var seen = Object.create(null);
    return actions.map(function (a, i) {
      var who = a[rate.key];
      if (!base[i] || who === null || who === undefined) return false;
      var bucket = JSON.stringify(rate.period === 'day' ? [who, a.day] : [who, a.day, a.hour]);
      seen[bucket] = (seen[bucket] || 0) + 1;
      return rate.op === '>' ? seen[bucket] > rate.limit : seen[bucket] >= rate.limit;
    });
  }

  // --- Plain English --------------------------------------------------------

  var E_RATE = /\b(?:(no more than|not more than|at most|up to|max(?:imum)? of|max)|(more than|over))\s+(\d+)\s+([a-z_]+)\s+(?:per|a|an|each|every)\s+(customer|agent)\s+(?:per|a|an|each|every)\s+(day|hour)\b/;
  var E_SAYS = /\b(?:when|if|where|whenever)\s+(?:the\s+)?(?:customer|user|request|message)\s+(?:says|said|writes|wrote|mentions|mentioned|contains|includes|uses the word|asks for|asks to)\s+("[^"]+"|'[^']+'|[a-z0-9]+)/;
  var E_AMOUNT = /\b(over|above|more than|greater than|exceeding|at least|under|below|less than|at most)\s+\$?(\d[\d,]*(?:\.\d+)?)(?:\s*(?:dollars|usd|euros|euro|eur|pounds|gbp))?(?![\w.])/;
  var E_HUMAN = /\b(?:needs?|requires?|go(?:es)? to|gets?|get sent to|(?:are|is|be) sent to|sent to|go through|wait for|hold for|held for)\s+(?:an?\s+|the\s+)?(?:human|person|reviewer|manager|approval|review|human review|manual review|sign-off|signoff)(?:\s+(?:for\s+)?(?:review|approval|first))?\b|\b(?:to|for)\s+(?:an?\s+|the\s+)(?:human|person|reviewer|manager)(?:\s+(?:for\s+)?(?:review|approval|first))?\b/;
  var E_BLOCK = /^(?:block|stop|deny|reject|prevent|forbid|never allow|don't allow|do not allow|never|no)\b|\b(?:are|is|get|gets|should be|must be|be)?\s*(?:blocked|stopped|denied|rejected|forbidden|not allowed)\b/;
  var E_ALLOW = /^(?:always\s+)?allow\b|\b(?:are|is|be)?\s*(?:always\s+)?allowed\b/;
  var E_ANY = /\b(?:any actions?|all actions|every action|anything|actions?|any tool)\b/;
  var AMOUNT_OPS = { 'over': '>', 'above': '>', 'more than': '>', 'greater than': '>', 'exceeding': '>',
    'at least': '>=', 'under': '<', 'below': '<', 'less than': '<', 'at most': '<=' };
  var FILLER = ['the', 'a', 'an', 'all', 'every', 'each', 'that', 'which', 'should', 'must', 'will', 'always',
    'be', 'is', 'are', 'of', 'for', 'by', 'with', 'on', 'to', 'please', 'only', 'send', 'route', 'hold',
    'any', 'calls', 'call', 'tool', 'tools'];

  function stem(w) {
    if (w.length > 4 && /ies$/.test(w)) w = w.slice(0, -3) + 'y';
    else if (/sses$/.test(w)) w = w.slice(0, -2);
    else if (/s$/.test(w) && !/ss$/.test(w)) w = w.slice(0, -1);
    var ends = ['ation', 'ion'];
    for (var i = 0; i < ends.length; i++) {
      var e = ends[i];
      if (w.slice(-e.length) === e && w.length - e.length >= 4) return w.slice(0, -e.length);
    }
    return w;
  }

  function toolsFor(word, tools) {
    var exact = tools.filter(function (t) { return t.toLowerCase() === word; });
    if (exact.length) return exact;
    var s = stem(word);
    return tools.filter(function (tool) {
      return tool.split(/[_\-.]|(?<=[a-z])(?=[A-Z])/).some(function (part) {
        part = part.toLowerCase();
        return part && (part === s || (s.length >= 4 && part.length >= 4 && (part.indexOf(s) === 0 || s.indexOf(part) === 0)));
      });
    });
  }

  function union(a, b) { b.forEach(function (x) { if (!has(a, x)) a.push(x); }); return a; }
  function intersect(a, b) { return a.filter(function (x) { return has(b, x); }); }

  function target(text, tools) {
    var anyWord = E_ANY.test(text);
    text = text.replace(new RegExp(E_ANY.source, 'g'), ' ');
    var found = [], unknown = [];
    text.split(/\band\b|\bor\b|,|\//).forEach(function (group) {
      var words = (group.match(/[a-z0-9_'.$-]+/g) || []).filter(function (w) { return !has(FILLER, w); });
      var hits = null;
      words.forEach(function (w) {
        var got = toolsFor(w, tools);
        if (!got.length) { unknown.push(w); return; }
        hits = hits === null ? got : intersect(hits, got);
      });
      if (hits !== null) {
        if (!hits.length) unknown.push(words.join(' '));
        union(found, hits);
      }
    });
    if (!found.length && !unknown.length && !anyWord) unknown.push('(which actions?)');
    return [anyWord && !found.length ? null : found, unknown];
  }

  function cut(text, m) { return text.slice(0, m.index) + ' ' + text.slice(m.index + m[0].length); }

  function english(text, tools) {
    var raw = text;
    text = text.toLowerCase().replace(/\u2019/g, "'").replace(/\u201c/g, '"').replace(/\u201d/g, '"');
    text = text.replace(/\s+/g, ' ').trim().replace(/[.!]+$/, '');
    var where = [], rate = '', effect = null, noun = '', m;
    if ((m = E_RATE.exec(text))) {
      rate = ' per ' + m[5] + ' per ' + m[6] + ' > ' + parseInt(m[3], 10);
      noun = m[4];
      effect = m[1] ? 'block' : null;
      text = cut(text, m);
    }
    if ((m = E_SAYS.exec(text))) {
      where.push('request contains ' + JSON.stringify(m[1].replace(/^["']+|["']+$/g, '')));
      text = cut(text, m);
    }
    if ((m = E_AMOUNT.exec(text))) {
      where.unshift('amount ' + AMOUNT_OPS[m[1]] + ' ' + fmtNumber(number(m[2])));
      text = cut(text, m);
    }
    var said = [];
    [[E_HUMAN, 'human'], [E_ALLOW, 'allow'], [E_BLOCK, 'block']].forEach(function (p) {
      text = text.trim();
      var mm = p[0].exec(text);
      if (mm) { said.push(p[1]); text = cut(text, mm); }
    });
    if (said.length > 1) fail('"' + raw + '" asks for more than one thing. Pick one of block, human or allow');
    effect = said.length ? said[0] : effect;
    if (effect === null)
      fail('"' + raw + '" does not say what should happen. End it with "need a human", or start with block. Or write it in the rule language: ' + suggest(tools));
    var t = target(noun + ' ' + text, tools), found = t[0], unknown = t[1];
    if (unknown.length)
      fail('"' + raw + '": Throttle did not understand ' + unknown.map(function (w) { return '"' + w + '"'; }).join(', ')
        + '. Name a tool from the log, or write it in the rule language: ' + suggest(tools));
    var tgt = 'any';
    if (found && found.length === 1) tgt = found[0];
    else if (found && found.length) where.unshift('tool in [' + found.slice().sort().join(', ') + ']');
    return tgt + (where.length ? ' where ' + where.join(' and ') : '') + rate + ' -> ' + effect;
  }

  function suggest(tools) {
    var tool = tools.filter(function (t) { return t.toLowerCase().indexOf('refund') !== -1; })[0] || tools[0] || 'refund_order';
    return tool + ' where amount > 200 -> human';
  }

  function read(text, tools) {
    text = text.trim();
    if (!text) fail('the rule is empty. Write rules like: ' + EXAMPLE);
    var isEnglish = !RULE_LANGUAGE.test(text);
    var rule = parseRule(isEnglish ? english(text, tools) : text);
    rule.text = text; rule.english = isEnglish; rule.parsed = canonical(rule);
    return rule;
  }

  // The page carries actions as compact rows (see rehearse_page._embed). Turn them back into objects.
  function decode(D) {
    return D.rows.map(function (r) {
      var a = { id: r[0], day: r[1], hour: r[2], clock: r[3], tool: D.tools[r[4]], amount: r[5],
        customer: r[6] === null ? null : (D.values ? D.customers[r[6]] : '#' + r[6]),
        agent: r[7] === null ? null : D.agents[r[7]], outcome: r[8] === null ? null : D.outcomes[r[8]],
        currency: D.currency, request: null, arguments: {} };
      if (D.values) { a.request = r[9]; a.arguments = r[10]; }
      return a;
    });
  }

  var api = { read: read, decode: decode, parseRule: parseRule, canonical: canonical, matches: matches, english: english, RuleError: RuleError };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ThrottleRules = api;
})(this);
