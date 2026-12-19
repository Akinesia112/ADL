"""Log probability of an option index, restricted to strings that are valid option indices.

Up to 9 options this is one softmax over the index digits at the answer position (the digits
adl.evaluate reads as logit_pred). With 10 or more, an index has up to two digits: the first digit
is scored among the possible first digits; then, with that digit teacher-forced, the next token is
scored among "end of number" (every non-digit token pooled) and the digits that complete a valid
index. The scores of all valid indices sum to probability 1.
"""
import torch


class AnswerScore:
    def __init__(self, tok, n_options, device):
        self.n = n_options
        self.valid = [str(i) for i in range(1, n_options + 1)]
        self.first = sorted({s[0] for s in self.valid})
        self.digit = {d: tok.convert_tokens_to_ids(d) for d in "0123456789"}
        self.device = device

    def _ids(self, digits):
        return torch.tensor([self.digit[d] for d in digits], dtype=torch.long, device=self.device)

    def _forward(self, thinker, batch, digit):
        """Logits after the prompt and, with `digit` teacher-forced, after that digit: (2, vocab)."""
        forced = dict(batch)
        one = torch.ones((1, 1), dtype=batch["input_ids"].dtype, device=self.device)
        forced["input_ids"] = torch.cat([batch["input_ids"], one * self.digit[digit]], 1)
        forced["attention_mask"] = torch.cat([batch["attention_mask"], torch.ones_like(one)], 1)
        # .to(): with the layers split over several cards the logits come back on the last one
        return thinker(**forced, use_audio_in_video=False).logits[0, -2:].float().to(self.device)

    def _second(self, logits, first):
        """Digits that can follow `first`, and log P over [end of number] + those digits."""
        seconds = [s[1] for s in self.valid if len(s) == 2 and s[0] == first]
        non_digit = torch.ones(logits.shape[0], dtype=torch.bool, device=self.device)
        non_digit[self._ids("0123456789")] = False
        cand = torch.cat([torch.logsumexp(logits[non_digit], 0)[None], logits[self._ids(seconds)]])
        return seconds, torch.log_softmax(cand, 0)

    def __call__(self, thinker, batch, k):
        """m = log P(index k), differentiable (used by adl.attribute)."""
        ans = str(k)
        if self.n <= 9:
            logits = thinker(**batch, use_audio_in_video=False).logits[0, -1].float()
            return torch.log_softmax(logits[self._ids(self.first)], 0)[self.first.index(ans)]
        logits = self._forward(thinker, batch, ans[0])
        m = torch.log_softmax(logits[0, self._ids(self.first)], 0)[self.first.index(ans[0])]
        seconds, lp2 = self._second(logits[1], ans[0])
        return m + lp2[0 if len(ans) == 1 else 1 + seconds.index(ans[1])]

    def answers(self, thinker, batch):
        """m = log odds that the first answer token is a valid first index digit rather than any other token.
        Low when the model starts a refusal ("I'm not sure ...") instead of a number (T18). Log odds, not
        log P: the model almost always answers, and log P near 0 has almost no gradient."""
        logits = thinker(**batch, use_audio_in_video=False).logits[0, -1].float()
        first = torch.zeros(logits.shape[0], dtype=torch.bool, device=self.device)
        first[self._ids(self.first)] = True
        return torch.logsumexp(logits[first], 0) - torch.logsumexp(logits[~first], 0)

    def option_logprobs(self, thinker, batch):
        """log P of every valid index, scored as __call__ scores one: {"1": ..., "20": ...}.
        One forward per first digit that starts a two-digit index (two for 20 options)."""
        out = {}
        for d in sorted({s[0] for s in self.valid if len(s) == 2}):
            logits = self._forward(thinker, batch, d)
            if not out:  # the prompt is the same in every forward: score the first digit once
                lp1 = torch.log_softmax(logits[0, self._ids(self.first)], 0)
                out = {f: lp1[j] for j, f in enumerate(self.first)}
            seconds, lp2 = self._second(logits[1], d)
            head = lp1[self.first.index(d)]
            out[d] = head + lp2[0]
            out.update({d + s: head + lp2[1 + j] for j, s in enumerate(seconds)})
        return {k: float(v) for k, v in out.items()}
