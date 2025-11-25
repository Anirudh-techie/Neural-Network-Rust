use std::time::Instant;

use nn::{FitArgs, Network, NetworkParams,Data};

use crate::data::{get_mnist_train, get_mnist_test};

pub mod nn;
pub mod data;

fn main() {
   let t1 = Instant::now();
    let mut nn = Network::new(NetworkParams {
        input_size: 2,
        hidden_layers: vec![10000,5000,2500,2000],
        output_size: 1,
    });
    let ds = vec![
       Data{
         input: vec![0.0,0.0],
         expected: vec![0.0],
       },
         Data{
            input: vec![0.0,1.0],
            expected: vec![1.0],
         },
         Data{
            input: vec![1.0,0.0],
            expected: vec![1.0],
         },
         Data{
            input: vec![1.0,1.0],
            expected: vec![0.0],
         },

    ];
   //  let test_ds = get_mnist_test();
    

    let args = FitArgs {
        ds:&ds,
        lr: 0.01,
        epochs: 100,
    };
    nn.fit(args);
    let t2 = Instant::now();
    let time = t2 - t1;
    println!("Time Taken - {}",time.as_millis());
    
   //  nn.test(&test_ds);
}
