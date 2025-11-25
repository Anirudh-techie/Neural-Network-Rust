use crate::nn::Data;

pub fn get_mnist_train() -> Vec<Data> {
    let mut data = csv::Reader::from_path("mnist_train.csv").unwrap();
    let mut ds: Vec<Data> = vec![];

    let iter = data.records();
    for r in iter {
        let record = r.unwrap();
        let mut fields = record.iter();
      let label = fields.next().unwrap();
        let label_num = label.parse::<i32>().unwrap() as usize;

        let input: Vec<f64> = fields
            .map(|x| x.parse::<i32>().unwrap() as f64 / 255. )
            .collect();

        let mut expected: Vec<f64> = std::iter::repeat(0.).take(10).collect();
        expected[label_num] = 1.;

        ds.push(Data { expected, input });
    }
    ds
}


pub fn get_mnist_test() -> Vec<Data> {
   let mut data = csv::Reader::from_path("mnist_test.csv").unwrap();
   let mut ds: Vec<Data> = vec![];

   let iter = data.records();
   for r in iter {
       let record = r.unwrap();
       let mut fields = record.iter();
     let label = fields.next().unwrap();
       let label_num = label.parse::<i32>().unwrap() as usize;

       let input: Vec<f64> = fields
           .map(|x| x.parse::<i32>().unwrap() as f64 / 255. )
           .collect();

       let mut expected: Vec<f64> = std::iter::repeat(0.).take(10).collect();
       expected[label_num] = 1.;

       ds.push(Data { expected, input });
   }
   ds
}