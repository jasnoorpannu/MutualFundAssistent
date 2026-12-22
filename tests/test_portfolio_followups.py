import unittest
from unittest.mock import Mock

from src.generation.answerer import Answerer
from src.market.base import Quote


class PortfolioConversation(unittest.TestCase):
    def setUp(self):
        self.portfolios = Mock()
        self.search = Mock()
        self.market = Mock()
        self.search.resolve.side_effect = lambda company: company
        self.market.get_intraday.side_effect = lambda name: Quote(name, 'price', {'A': 1, 'B': 3, 'C': 8}[name])
        self.portfolios.top.side_effect = lambda scheme, limit: {
            'fund_name': scheme, 'as_of': '30-11-2026', 'source': 'Disclosure', 'source_url': scheme,
            'holdings': [{'company': name, 'weight_pct': weight} for name, weight in
                         (('A', 9), ('B', 5), ('C', 1 if scheme == 'Alpha Fund' else 3))]}
        self.app = self.session()

    def session(self):
        return Answerer(fund_holdings_provider=self.portfolios, stock_search=self.search,
                        adapter=self.market, llm=False, interpreter=Mock())

    def test_projection_preserves_price_order_and_disclosure(self):
        self.app.answer('Top 2 companies by stock price in Alpha Fund')
        for query in ('what are the holdings of these companies in percentage in the fund',
                      'the companies you listed 2 questions ago'):
            answer = self.app.answer(query)
            self.assertEqual(answer.text.splitlines()[1:], ['1. C — 1.00% of the fund.', '2. B — 5.00% of the fund.'])
            self.assertIn('Alpha Fund as of 30-11-2026', answer.text)
            self.assertEqual(answer.citations, ['Disclosure: Alpha Fund'])
        self.assertEqual(self.portfolios.top.call_count, 1)
        self.assertEqual(self.search.resolve.call_count, 3)
        self.assertEqual(self.market.get_intraday.call_count, 3)

    def test_named_scheme_price_ranking_is_not_limited_to_previous_holdings(self):
        fund = 'QUANTUM SMALL CAP FUND'
        self.portfolios.top.side_effect = None
        self.portfolios.top.return_value = {
            'fund_name': fund, 'as_of': '30-11-2026', 'source': 'Disclosure', 'source_url': fund,
            'holdings': [{'company': name, 'weight_pct': 10 - i} for i, name in enumerate('ABCDEFG')]}
        prices = dict(zip('ABCDEFG', [20, 15, 5, 10, 30, 90, 80]))
        self.market.get_intraday.side_effect = lambda name: Quote(name, 'price', prices[name])

        holdings = self.app.answer(f'Tell me the top 5 companies according to holdings in {fund}')
        self.assertEqual([row.company for row in holdings.portfolio.rows], list('ABCDE'))
        quotes = self.app.answer('What are their stock prices')
        self.assertEqual([q.ticker for q in quotes.quotes], list('ABCDE'))
        suffix = f'What are the top 5 stocks in {fund} according to Stock Prices'
        for question in (suffix, suffix, f'What are the top 5 stocks according to stock prices in {fund}?'):
            with self.subTest(question=question):
                result = self.app.answer(question)
                self.assertEqual([q.ticker for q in result.quotes], list('FGEAB'))
                self.assertEqual(result.portfolio.scheme, fund)
        by_weight = self.app.answer(f'What are the top 5 stocks in {fund} by portfolio weight?')
        self.assertEqual([row.company for row in by_weight.portfolio.rows], list('ABCDE'))
        quote_leaders = self.app.answer(f'Give me the stock prices of the top 5 stocks in {fund}')
        self.assertEqual([q.ticker for q in quote_leaders.quotes], list('ABCDE'))

    def test_overlapping_companies_across_schemes(self):
        self.app.answer('Top 2 companies by price in Alpha Fund')
        self.app.answer('Top 1 companies by price in Beta Fund')
        answer = self.app.answer('Show portfolio weights for those from two questions ago')
        self.assertEqual(answer.parsed.companies, ['C', 'B'])
        self.assertIn('C — 1.00%', answer.text)
        self.assertNotIn('Beta Fund', answer.text)

    def test_clarification_counts_and_remembers_field(self):
        self.app.answer('Top 1 companies by price in Alpha Fund')
        self.assertTrue(self.app.answer('Their weights from six turns ago?').parsed.needs_clarification)
        self.assertIn('C — 1.00%', self.app.answer('the companies you listed 2 questions ago').text)
        self.assertTrue(self.session().answer('What are their portfolio weights?').parsed.needs_clarification)

    def test_price_refresh_keeps_weight_even_if_quote_unavailable(self):
        self.app.answer('Top 2 stocks in Alpha Fund')
        self.market.get_intraday.side_effect = lambda name: Quote(name, 'price', None, status='unavailable')
        self.app.answer('tell me their stock prices')
        self.assertEqual(self.app.answer('show their portfolio weights').text.splitlines()[1:],
                         ['1. A — 9.00% of the fund.', '2. B — 5.00% of the fund.'])
