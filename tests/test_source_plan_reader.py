import unittest

from asa_arknight_story_agent.narrative_agent import DecisionError,Evidence
from asa_arknight_story_agent.narrative_client import ModelError
from asa_arknight_story_agent.source_plan_reader import SourcePlanReader


class Stub:
    def __init__(self,result):self.result=result;self.requests=[];self.receipts=[{'old_request':True}]
    def complete(self,messages):
        self.requests.append(messages)
        if isinstance(self.result,Exception):raise self.result
        self.receipts.append({'new_request':True})
        return self.result


class SourcePlanReaderTests(unittest.TestCase):
    def test_keeps_all_passages_long_answer_and_more_than_two_citations(self):
        documents=[Evidence(str(i),'甲：原文'+str(i)+'\n续行不改变。') for i in range(1,5)]
        text='完整的答复。'*150
        output={'next_action':'answer_directly','supported_facts':[{'fact':text,'evidence_ids':['E1','E2','E3','E4']}]}
        planner,writer=Stub({'subquestions':[]}),Stub(output)
        result=SourcePlanReader(planner,writer).ask('这段话的来龙去脉？',evidence=documents)
        self.assertEqual(result['native_output'],output)
        self.assertIn(text,result['answer'])
        self.assertEqual(len(result['claims'][0]['evidence']),4)
        for request in [planner.requests[0],writer.requests[0]]:
            for document in documents:self.assertIn(document.text,request[1]['content'])
        self.assertEqual(result['receipts']['planning'],[{'new_request':True}])
        self.assertEqual(result['receipts']['answer'],[{'new_request':True}])

    def test_unknown_reference_is_rejected_without_dropping_the_fact(self):
        output={'next_action':'answer_directly','supported_facts':[{'fact':'答复','evidence_ids':['E2']}]}
        writer=Stub(output)
        with self.assertRaises(DecisionError):
            SourcePlanReader(Stub({}),writer).ask('谁？',evidence=[Evidence('one','原文')])
        self.assertEqual(writer.result,output)

    def test_planning_failure_is_null_in_second_request(self):
        writer=Stub({'next_action':'abstain','reason':'原文未说明。'})
        result=SourcePlanReader(Stub(ModelError('Unavailable')),writer).ask('何时？',evidence=[Evidence('one','无日期。')])
        self.assertTrue(writer.requests[0][1]['content'].endswith('null'))
        self.assertEqual(result['answer'],'原文未说明。')
        self.assertEqual(result['trace'][0]['stage'],'source_plan_failed')


if __name__=='__main__':unittest.main()
