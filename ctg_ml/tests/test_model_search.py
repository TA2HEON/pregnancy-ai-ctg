import unittest
import numpy as np
from search_local_models import candidates, fit_model, threshold_choice, choose_models


class SearchSafetyTests(unittest.TestCase):
    def test_derived_feature_preprocessing_does_not_learn_test_values(self):
        spec=next(s for s in candidates() if s['family']=='logistic')
        x=np.array([[1.,np.nan],[2.,2.],[3.,4.],[4.,6.],[100000.,999999.]])
        y=np.array([0,0,1,1,1]);model=fit_model(spec,x,y,np.arange(4),42)
        np.testing.assert_allclose(model[0].statistics_,[2.5,4.])
        np.testing.assert_allclose(model[1].mean_,[2.5,4.])
        self.assertTrue(np.isfinite(model.predict_proba(x[-1:])).all())

    def test_selection_uses_validation_predictions_and_fixed_threshold_grid(self):
        y=np.array([0,0,1,1]);p=np.array([[.1,.8],[.2,.7],[.8,.2],[.9,.1]])
        choice=choose_models([{'id':'a'},{'id':'b'}],p,y)
        self.assertEqual(choice['single_index'],0)
        self.assertEqual(choice['loss_single_index'],0)
        self.assertEqual(choice['single_threshold'],.5)
        self.assertEqual(choice['ensemble_weights'],[1.,0.])
        self.assertEqual(threshold_choice(y,p[:,0]),.5)

    def test_fusion_accepts_raw_and_tabular_input_with_gradient(self):
        import torch
        from search_fusion_local import FusionCNN
        torch.set_num_threads(1)
        for n in [0,26,34]:
            model=FusionCNN(n);x=torch.zeros(2,4,7200);features=torch.zeros(2,n)
            result=model(x,features);self.assertEqual(tuple(result.shape),(2,))
            result.sum().backward()
            self.assertIsNotNone(model.encoder.encoder[0].weight.grad)


if __name__=='__main__':unittest.main()
